//! Model-facing tools for launching and controlling Mimir subagents.

use mimir_tools::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolPresentationOverride, ToolPreviewPolicy, ToolResult, ToolRetryPolicy, explicit_contract,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::definition::{
    AGENT_TOOL_NAME, GET_SUBAGENT_RESULT_TOOL_NAME, SEND_SUBAGENT_MESSAGE_TOOL_NAME,
    WAIT_FOR_UPDATES_TOOL_NAME,
};
use super::runs::{SubagentRequest, SubagentRunStatus, SubagentRuns};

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

/// Root-only wait for input that the next model boundary delivers.
#[derive(Clone)]
pub(crate) struct WaitForUpdatesTool {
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
#[serde(deny_unknown_fields)]
struct ResultInput {
    agent_id: String,
}

const WAIT_FOR_UPDATES_DEFAULT_SECONDS: u16 = 900;
const WAIT_FOR_UPDATES_MAX_SECONDS: u16 = 3600;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WaitForUpdatesInput {
    timeout_seconds: Option<u16>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MessageInput {
    agent_id: String,
    attempt: std::num::NonZeroU32,
    message: String,
}

const CATALOG_MAX_DEFINITIONS: usize = 12;
const CATALOG_DESCRIPTION_CHARS: usize = 140;
const CATALOG_CHARS: usize = 2_500;
const CATALOG_OMITTED: &str =
    "- [additional definitions omitted; an explicit @agent mention remains authoritative]\n";

const REASONING_LEVELS: [&str; 7] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The `delegation` runtime section: what the `agent` tool can launch now.
pub(crate) fn delegation_catalog(runs: &SubagentRuns) -> String {
    let definitions = runs.types();
    let mut output = format!(
        "The agent tool's concurrency limit is {}. Launchable definitions:\n",
        runs.max_concurrent()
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

impl AgentTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn execution_presentation(background: bool) -> ToolPresentation {
        let title = if background {
            "Start background agent"
        } else {
            "Run agent"
        };
        ToolPresentation::new(ToolDisplayKind::Agent, title)
            .with_running_title(if background {
                "Starting background agent"
            } else {
                "Running agent"
            })
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn background_receipt(status: &str, run_id: &str, attempt: u32) -> String {
        format!(
            "Background subagent admitted as {status} with ID {run_id}, attempt {attempt}. Use this exact agent_id and attempt with send_subagent_message; status may change before delivery. While queued or running, it owns its assignment; do not duplicate that work. Completion arrives automatically. Continue meaningful independent work; when blocked on the required result, call wait_for_updates. Do not invent busywork, poll, sleep, or finish before integrating and verifying required results."
        )
    }
}

impl GetSubagentResultTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn result_presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Agent, "Get agent result")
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
        ToolPresentation::new(ToolDisplayKind::Agent, "Check agent result")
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
        ToolPresentation::new(ToolDisplayKind::Agent, "Send agent guidance")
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

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let background = input
            .get("run_in_background")
            .and_then(Value::as_bool)
            .unwrap_or_else(default_background);
        let mut presentation = Self::execution_presentation(background);
        match input.pointer("/operation/kind").and_then(Value::as_str) {
            Some("continue") => {
                presentation.title = "Continue agent".to_string();
                presentation.running_title = Some("Continuing agent".to_string());
            }
            Some("replace") => {
                presentation.title = "Replace agent".to_string();
                presentation.running_title = Some("Replacing agent".to_string());
            }
            _ => {}
        }
        let role = input
            .pointer("/operation/agent")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                let handle = input.pointer("/operation/handle").and_then(Value::as_str)?;
                self.runs.snapshot(handle).map(|snapshot| snapshot.agent)
            });
        if let Some(description) = input.get("description").and_then(Value::as_str)
            && !description.trim().is_empty()
        {
            if let Some(role) = role.filter(|role| !role.trim().is_empty()) {
                let mut chars = role.trim().chars();
                let role = chars
                    .next()
                    .unwrap()
                    .to_uppercase()
                    .chain(chars)
                    .collect::<String>();
                presentation.title = format!("{role}: {}", description.trim());
            } else {
                presentation.summary = Some(description.trim().to_string());
            }
        }
        presentation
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
                    "description": "Return immediately while the child continues (default true); choose background when meaningful parent work can overlap. Set false for justified sequential delegation for quality or context, not speed."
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
            "Capability: starts or continues a session-scoped child in the shared working tree. Work directly by default. Honor explicit delegation requests; otherwise delegate only when concrete parallel benefit, context compression, genuine specialization, or risk-justified independent review outweighs launch, coordination, and integration overhead. Size or separability alone is not enough. Background delegation needs meaningful concurrent parent work, not a token task before waiting. Sequential delegation must justify quality or context benefits, not speed. Give each child a concrete objective, relevant context, scope, and expected result. Children run concurrently up to the limit and overflow queues. Queued/running work is exclusively child-owned: do not duplicate it. The parent must integrate required results and verify the combined outcome. run_in_background defaults to true; explicit false waits for the result. Fresh launch uses a fresh conversation. Continue reuses the terminal worker conversation, including persisted conversation restoration after reopening the same saved session when available. Reopening refreshes current runtime configuration; it does not preserve live processes or automatically resume interrupted work. Revalidate the current workspace. Replace uses a fresh conversation when the assignment needs a different approach. Background completion arrives automatically. Once launched, continue independent work; when blocked on a required result, call wait_for_updates. Do not poll, sleep, or finish before integrating required results. Model and reasoning_level are opt-in for a fresh launch or replacement only. A definition-pinned value wins; otherwise an omitted value inherits the parent. Model accepts configured names, fuzzy selectors, and provider/model selectors. reasoning_level accepts one of: {}; invalid values are rejected before launch. The launchable definitions and the concurrency limit are in the `delegation` runtime section.",
            REASONING_LEVELS.join(", "),
        );
        explicit_contract(
            self,
            "Launch or continue a Mimir subagent. Its final answer is the retained result; request the evidence and verification you need in the brief, not a JSON reporting envelope.",
            &capability,
            &[
                r#"{"operation":{"kind":"launch","agent":"explore"},"brief":{"objective":"Summarize cross-crate authentication flow while I implement the independent audit-log change","verification":["Return a compact map with concrete files and symbols"]},"description":"Map auth flow"}"#,
                r#"{"operation":{"kind":"continue","handle":"agent-3f8b2c"},"brief":{"objective":"Resolve the validation edge case using your retained investigation","scope":"crates/auth/src/validation.rs","verification":["Add and run the focused regression"]},"description":"Correct auth tests","run_in_background":false}"#,
                r#"{"operation":{"kind":"launch","agent":"general-purpose"},"model":"chatgpt/gpt-5.6-terra","reasoning_level":"high","brief":{"objective":"Implement validation regression tests while I update the independent audit-log module","scope":"crates/auth/tests/validation.rs","verification":["Run the focused regression"]},"description":"Test validation"}"#,
                r#"{"operation":{"kind":"launch","agent":"review"},"reviews":"agent-3f8b2c","brief":{"objective":"Independently check the completed authentication change for privilege escalation before release"},"description":"Review high-risk auth change","run_in_background":false}"#,
            ],
            "Use launch for new scope or independent review; continue the same terminal handle for related follow-ups where retained conversation and evidence remain useful, including after reopening the same saved session. Continue does not accept model or reasoning_level; it keeps the retained launch configuration, while a cold rebuild uses current definition and parent defaults. Continue retains the worker role: explore and review remain read-only. Replace with general-purpose when a follow-up needs implementation, or when the strategy was wrong. Steer queued/running handles instead. Reviews are fresh launches against completed targets. depends_on accepts unique exact handles for fan-in. Unknown definitions and relation handles are rejected. If an explicit model cannot be resolved, use a configured suggestion or omit it to inherit. In Plan Mode choose a Plan-eligible definition.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: AgentInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid agent input: {error}")),
        };
        let presentation = ToolPresentationOverride::default();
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
            parent_invocation_id: ctx.invocation_id.clone(),
        };
        let admitted = match operation {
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
        let run_id = admitted.id.clone();
        let presentation = presentation
            .with_summary(&admitted.description)
            .with_subagent(admitted.presentation());
        if input.run_in_background {
            return ToolResult::success(Self::background_receipt(
                admitted.status.as_str(),
                &run_id,
                admitted.attempt,
            ))
            .with_presentation(presentation);
        }

        let mut cancellation_guard =
            ForegroundCancellationGuard::new(self.runs.clone(), run_id.clone(), admitted.attempt);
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
        outcome_result(outcome, presentation, true)
    }
}

#[async_trait::async_trait]
impl Tool for GetSubagentResultTool {
    fn name(&self) -> &str {
        GET_SUBAGENT_RESULT_TOOL_NAME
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
                "agent_id": subagent_handle_schema("Subagent handle beginning with `agent-`, returned by the agent tool. Never use a shell session_id.")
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
            "Capability: returns the full retained output for a session worker handle. An active run returns one status snapshot without blocking. Foreground launches already return their result directly, and background completion is announced automatically. Retrieve after completion when the preview was truncated. To wait for completion, call wait_for_updates instead. Do not poll repeatedly or pair this tool with sleeps.",
            &[r#"{"agent_id":"agent-3f8b2c"}"#],
            "Use the exact agent_id from the launch result or completion notification. A successful terminal retrieval consumes the redundant automatic follow-up while retaining the result for later recovery. Do not retrieve again unless prior output was compacted or unavailable. Completed, failed, deadline, stopped, and interrupted handles may be continued with the agent tool; queued or running handles must be steered instead.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: ResultInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid result input: {error}")),
        };

        let agent_id = match validate_subagent_handle(&input.agent_id) {
            Ok(agent_id) => agent_id.to_string(),
            Err(error) => {
                return contract_error(error);
            }
        };
        match self.runs.outcome(&agent_id) {
            Ok(Some(outcome)) => {
                let include_usage = self.runs.claim_completion(&agent_id);
                outcome_result(
                    Ok(outcome),
                    ToolPresentationOverride::default(),
                    include_usage,
                )
            }
            Ok(None) => match self.runs.snapshot(&agent_id) {
                Some(snapshot) => {
                    let timing = snapshot.remaining.map_or_else(
                        || {
                            format!(
                                "{} elapsed",
                                crate::duration::format_duration(snapshot.elapsed)
                            )
                        },
                        |remaining| {
                            format!("{} remaining", crate::duration::format_duration(remaining))
                        },
                    );
                    ToolResult::success(format!(
                        "Subagent {} is {}: {} ({timing}, phase {}, {} tool uses).",
                        agent_id,
                        snapshot.status.as_str(),
                        snapshot.activity,
                        snapshot.phase,
                        snapshot.tool_uses
                    ))
                    .with_presentation(Self::status_presentation(&snapshot).into())
                }
                None => contract_error(format!("Unknown subagent '{agent_id}'")),
            },
            Err(error) => contract_error(error),
        }
    }
}

impl WaitForUpdatesTool {
    pub(crate) fn new(runs: SubagentRuns) -> Self {
        Self { runs }
    }

    fn presentation() -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::Generic, "Wait for updates")
            .with_running_title("Waiting for updates")
            .with_preview(ToolPreviewPolicy::Compact)
            .quiet()
    }

    /// Concrete claimable input, preferring source counts over stale signal flags.
    fn pending(
        &self,
        signal: &mimir_tools::BoundarySignal,
        notices: Option<&crate::runtime::notices::SessionNotices>,
    ) -> Vec<String> {
        let mut pending = Vec::new();
        if signal.pending().steering {
            pending.push("user guidance".to_string());
        }
        let completions = self.runs.pending_completion_count();
        if completions > 0 {
            pending.push(counted(completions, "subagent completion"));
        }
        let notices = notices.map_or(0, crate::runtime::notices::SessionNotices::waking);
        if notices > 0 {
            pending.push(counted(notices, "plugin wake notice"));
        }
        pending
    }

    fn active_workers(&self) -> usize {
        self.runs
            .snapshots()
            .iter()
            .filter(|snapshot| snapshot.background && !snapshot.status.is_terminal())
            .count()
    }
}

fn counted(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

#[async_trait::async_trait]
impl Tool for WaitForUpdatesTool {
    fn name(&self) -> &str {
        WAIT_FOR_UPDATES_TOOL_NAME
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        Self::presentation()
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": WAIT_FOR_UPDATES_MAX_SECONDS,
                    "default": WAIT_FOR_UPDATES_DEFAULT_SECONDS,
                    "description": "Longest wait before returning with no update. Background work continues after a timeout."
                }
            },
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Wait for user guidance, subagent completions, or plugin wake notices.",
            "Capability: blocks until input for this session is ready, then returns what is pending; that input is delivered with this result at the next model boundary. Returns at once when something is already pending, and otherwise on user guidance, a background subagent completion, a plugin wake notice, timeout (default 900 s, maximum 3600 s), or cancellation. Use it only when no useful independent work remains; it replaces polling, sleeps, and repeated status checks. A timeout leaves background work running.",
            &["{}", r#"{"timeout_seconds":300}"#],
            "Read the delivered input before acting. After a timeout, decide whether waiting is still useful before calling again.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: WaitForUpdatesInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid wait input: {error}")),
        };
        let seconds = input
            .timeout_seconds
            .unwrap_or(WAIT_FOR_UPDATES_DEFAULT_SECONDS);
        if !(1..=WAIT_FOR_UPDATES_MAX_SECONDS).contains(&seconds) {
            return contract_error(format!(
                "timeout_seconds must be 1–{WAIT_FOR_UPDATES_MAX_SECONDS}"
            ));
        }
        let Some(signal) = ctx.extensions.get::<mimir_tools::BoundarySignal>() else {
            return contract_error(
                "wait_for_updates is available only to the session's root agent".to_string(),
            );
        };
        let notices = ctx
            .extensions
            .get::<crate::runtime::notices::SessionNotices>();
        let presentation = Self::presentation();
        let deadline =
            tokio::time::Instant::now() + std::time::Duration::from_secs(u64::from(seconds));
        loop {
            // Observe before checking sources so a racing signal still wakes this wait.
            let observed = signal.generation();
            let pending = self.pending(&signal, notices.as_deref());
            if !pending.is_empty() {
                return ToolResult::success(format!(
                    "Updates are ready: {}. They are delivered with this result; read them before acting.",
                    pending.join(", ")
                ))
                .with_presentation(presentation.with_summary(pending.join(", ")).into());
            }
            tokio::select! {
                biased;
                () = ctx.cancel_token.cancelled() => {
                    return ToolResult::error("Stopped waiting for updates; background work continues")
                        .with_presentation(presentation.into());
                }
                () = invocation_deadline(ctx.invocation_deadline) => {
                    return ToolResult::error("Stopped waiting at the parent invocation deadline; background work continues")
                        .with_presentation(presentation.into());
                }
                () = tokio::time::sleep_until(deadline) => {
                    return ToolResult::success(format!(
                        "No updates arrived within {seconds}s; {} still active. Continue useful work, or wait again only if the next step still depends on an update.",
                        counted(self.active_workers(), "background subagent")
                    ))
                    .with_presentation(presentation.with_summary("no updates").into());
                }
                () = signal.changed_after(observed) => {}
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
                "attempt": {"type": "integer", "minimum": 1, "maximum": u32::MAX, "description": "Exact attempt from that worker's admission receipt or session-worker snapshot. Never substitute a newer attempt automatically."},
                "message": {"type": "string", "description": "New facts, constraints, or corrected direction."}
            },
            "required": ["agent_id", "attempt", "message"],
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
            "Capability: queues material facts, constraints, or corrected direction for one exact queued or running child attempt. Queued guidance is retained before the child's first model request; running guidance is consumed at its next safe boundary without cancelling active work. A queued acknowledgement confirms enqueue, not that the child has read it. Send a concise, self-contained message only when new information changes the task. This tool does not launch, stop, or resume a subagent. Expected lifecycle races return structured not_delivered outcomes, not tool errors.",
            &[
                r#"{"agent_id":"agent-3f8b2c","attempt":1,"message":"Keep the public API unchanged and run the auth integration test before returning."}"#,
            ],
            "Require the exact agent_id and attempt from the admission receipt or session-worker snapshot. Missing or invalid attempts, unknown handles, and empty messages are errors. not_delivered includes reason, current_attempt, current_status, and action: terminal means retrieve/integrate the result and explicitly continue only if needed; finalizing means wait for completion rather than retrying; attempt_changed means reassess the newer attempt, never blindly resend to it. No message is enqueued on not_delivered.",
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
                return contract_error(error);
            }
        };
        if input.message.trim().is_empty() {
            return contract_error("message must not be empty");
        }
        match self.runs.steer(
            &agent_id,
            input.attempt.get(),
            input.message,
            super::runs::ControlSource::Parent,
        ) {
            Ok(delivery) => {
                use super::runs::AttemptRefusal;
                let (status, reason, action) = match delivery.refused {
                    None => (
                        "queued",
                        None,
                        "Guidance is queued for the next safe boundary; this does not confirm it has been read.",
                    ),
                    Some(AttemptRefusal::AttemptChanged) => (
                        "not_delivered",
                        Some("attempt_changed"),
                        "Reassess the current attempt and whether this guidance still applies. Do not blindly resend using a newer attempt.",
                    ),
                    Some(AttemptRefusal::Terminal) => (
                        "not_delivered",
                        Some("terminal"),
                        "Retrieve and integrate the result if needed. Use agent operation=continue with a new brief only for a necessary related follow-up.",
                    ),
                    Some(AttemptRefusal::Finalizing) => (
                        "not_delivered",
                        Some("finalizing"),
                        "Wait for its completion with wait_for_updates, then integrate the result. Do not retry steering this attempt.",
                    ),
                };
                ToolResult::success(
                    json!({
                        "status": status,
                        "agent_id": agent_id,
                        "attempt": input.attempt.get(),
                        "current_attempt": delivery.snapshot.attempt,
                        "current_status": delivery.snapshot.status.as_str(),
                        "reason": reason,
                        "action": action,
                    })
                    .to_string(),
                )
                .with_presentation(
                    Self::message_presentation()
                        .with_subagent(delivery.snapshot.presentation())
                        .with_title(if delivery.refused.is_some() {
                            "Agent guidance not delivered"
                        } else {
                            "Agent guidance queued"
                        })
                        .into(),
                )
            }
            Err(error) => {
                contract_error(error).with_presentation(self.presentation_for_id(&agent_id).into())
            }
        }
    }
}

fn terminal_status_note(snapshot: &super::runs::SubagentSnapshot) -> String {
    let operation = json!({"kind": "continue", "handle": snapshot.id});
    format!(
        "Subagent {} attempt {} is {} (terminal). send_subagent_message cannot resume this worker. For a related follow-up, use agent with \"operation\":{operation} plus a new brief and description; this explicitly continues the retained conversation. No restart happens automatically.",
        snapshot.id,
        snapshot.attempt,
        snapshot.status.as_str(),
    )
}

fn outcome_result(
    outcome: Result<super::runs::SubagentOutcome, String>,
    presentation: ToolPresentationOverride,
    include_usage: bool,
) -> ToolResult {
    match outcome {
        Ok(outcome) => {
            let completed = outcome.snapshot.status == SubagentRunStatus::Completed;
            let summary = outcome.snapshot.description.clone();
            let presentation = presentation
                .with_summary(summary)
                .with_subagent(outcome.snapshot.presentation());
            let mut content = terminal_status_note(&outcome.snapshot);
            if !completed {
                let error = outcome
                    .error
                    .unwrap_or_else(|| "No additional error detail was returned.".to_string());
                content.push_str("\n\n");
                content.push_str(&error);
            }
            let usage = outcome.usage;
            let result = outcome.result.unwrap_or_default();
            if !result.is_empty() {
                content.push_str("\n\n");
                content.push_str(&result);
            }
            let mut metadata = serde_json::Map::new();
            if include_usage {
                metadata.insert(
                    mimir_types::SUBAGENT_USAGE_METADATA_KEY.to_string(),
                    serde_json::json!(usage),
                );
            }
            let result = if completed {
                ToolResult::success(content)
            } else {
                ToolResult::error(content)
            }
            .with_presentation(presentation);
            if metadata.is_empty() {
                result
            } else {
                result.with_metadata(serde_json::Value::Object(metadata))
            }
        }
        Err(error) => contract_error(error).with_presentation(presentation),
    }
}

fn contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

struct ForegroundCancellationGuard {
    runs: SubagentRuns,
    run_id: String,
    attempt: u32,
    armed: bool,
}

impl ForegroundCancellationGuard {
    fn new(runs: SubagentRuns, run_id: String, attempt: u32) -> Self {
        Self {
            runs,
            run_id,
            attempt,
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
            let _ = self.runs.stop(
                &self.run_id,
                self.attempt,
                super::runs::ControlSource::Parent,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_requires_an_explicit_positive_attempt() {
        for input in [
            json!({"agent_id": "agent-test", "message": "new fact"}),
            json!({"agent_id": "agent-test", "attempt": 0, "message": "new fact"}),
            json!({"agent_id": "agent-test", "attempt": -1, "message": "new fact"}),
        ] {
            assert!(
                serde_json::from_value::<MessageInput>(input.clone()).is_err(),
                "{input}"
            );
        }
        assert!(
            serde_json::from_value::<MessageInput>(json!({
                "agent_id": "agent-test", "attempt": 2, "message": "new fact"
            }))
            .is_ok()
        );
    }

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
            result["properties"].as_object().unwrap().len(),
            1,
            "waiting belongs to wait_for_updates: {result}"
        );
        assert_eq!(
            steering.pointer("/properties/agent_id/pattern"),
            Some(&json!(SUBAGENT_HANDLE_PATTERN))
        );
        assert_eq!(
            steering["required"],
            json!(["agent_id", "attempt", "message"])
        );
        assert_eq!(steering["properties"]["attempt"]["minimum"], 1);
        assert_eq!(steering["properties"]["attempt"]["maximum"], u32::MAX);
        assert!(steering["properties"]["attempt"].get("default").is_none());
    }

    #[test]
    fn delegation_catalog_is_bounded_coarse_and_omits_internal_metadata() {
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

        let catalog = delegation_catalog(&runs);

        assert!(catalog.contains("concurrency limit is 3"));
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
            tool.presentation(&input).title,
            "Explore: Trace runtime budget"
        );
        for background in [false, true] {
            let mut explicit = input.clone();
            explicit["run_in_background"] = json!(background);
            let parsed = serde_json::from_value::<AgentInput>(explicit.clone()).unwrap();
            assert_eq!(parsed.run_in_background, background);
            assert_eq!(
                tool.presentation(&explicit).title,
                "Explore: Trace runtime budget"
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
            Box::new(SendSubagentMessageTool::new(runs.clone())),
            Box::new(WaitForUpdatesTool::new(runs)),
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
                    "Work directly by default",
                    "Honor explicit delegation requests",
                    "concrete parallel benefit",
                    "context compression",
                    "genuine specialization",
                    "risk-justified independent review",
                    "launch, coordination, and integration overhead",
                    "Size or separability alone is not enough",
                    "meaningful concurrent parent work",
                    "not a token task before waiting",
                    "Sequential delegation must justify quality or context benefits, not speed",
                    "concurrently up to the limit",
                    "exclusively child-owned",
                    "integrate required results",
                    "when blocked on a required result, call wait_for_updates",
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
                    "status snapshot without blocking",
                    "call wait_for_updates instead",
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
                    "without cancelling active work",
                    "Queued guidance is retained before the child's first model request",
                    "does not launch, stop, or resume",
                    "structured not_delivered outcomes, not tool errors",
                ],
            ),
            (
                "steering recovery",
                &steering.recovery,
                &[
                    "exact agent_id and attempt",
                    "Missing or invalid attempts",
                    "current_attempt, current_status, and action",
                    "explicitly continue only if needed",
                    "never blindly resend",
                ],
            ),
        ];
        for (section, text, needles) in invariants {
            for needle in *needles {
                assert!(text.contains(needle), "{section} lacks {needle:?}");
            }
        }

        for obsolete in [
            "Honor explicit delegation requests early",
            "prefer one or two useful children",
            "delegate substantial independent research",
            "including immediately after launching independent reviews",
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
    #[expect(
        clippy::too_many_lines,
        reason = "the contract assertions read as one checklist over the schema"
    )]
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
            "Continue retains the worker role",
            "Replace with general-purpose when a follow-up needs implementation",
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
        assert_eq!(review["run_in_background"], false);
        assert!(
            review["brief"]["objective"]
                .as_str()
                .unwrap()
                .contains("privilege escalation")
        );
        for example in &examples {
            if example["run_in_background"] != false {
                assert!(
                    example["brief"]["objective"]
                        .as_str()
                        .unwrap()
                        .contains("while I")
                );
            }
        }
        let background_description = schema["properties"]["run_in_background"]["description"]
            .as_str()
            .unwrap();
        assert!(background_description.contains("meaningful parent work can overlap"));
        assert!(background_description.contains("quality or context, not speed"));

        assert!(schema.pointer("/properties/operation").is_some());
        assert!(schema.pointer("/properties/agent").is_none());
        assert!(schema.pointer("/properties/handle").is_none());
        assert_eq!(
            schema.pointer("/properties/depends_on/uniqueItems"),
            Some(&Value::Bool(true))
        );
    }

    #[test]
    fn background_launch_receipt_states_only_active_run_lifecycle() {
        let receipt = AgentTool::background_receipt("queued", "agent-3f8b2c", 7);
        assert!(receipt.contains("attempt 7"));
        assert!(receipt.contains("exact agent_id and attempt"));

        assert!(receipt.contains("owns its assignment"));
        assert!(receipt.contains("do not duplicate that work"));
        assert!(receipt.contains("Completion arrives automatically"));
        assert!(receipt.contains("poll, sleep, or finish before integrating"));
        assert!(receipt.contains("call wait_for_updates"));
        assert!(receipt.contains("when blocked on the required result"));
        assert!(receipt.contains("Continue meaningful independent work"));
        assert!(receipt.contains("Do not invent busywork"));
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
    fn continuation_start_does_not_reuse_the_predecessor_attempt() {
        let runs = SubagentRuns::new("presentation-test", 1, |_| {});
        runs.insert_snapshot_for_test(
            test_outcome(SubagentRunStatus::Completed, Some("old result"), None).snapshot,
        );
        let presentation = AgentTool::new(runs).presentation(&json!({
            "operation": {"kind": "continue", "handle": "agent-opaque"},
            "brief": {"objective": "Verify the latest renderer"},
            "description": "Verify latest renderer",
            "run_in_background": false
        }));
        assert_eq!(presentation.title, "Explore: Verify latest renderer");
        assert!(
            presentation.summary.is_none(),
            "the description is already in the authored title"
        );
        assert!(
            presentation.subagent.is_none(),
            "only admission can bind the new attempt"
        );
    }

    #[test]

    fn foreground_and_background_starts_have_distinct_titles() {
        let foreground = AgentTool::execution_presentation(false);
        let background = AgentTool::execution_presentation(true);
        assert_eq!(foreground.title, "Run agent");
        assert_eq!(background.title, "Start background agent");
        assert_eq!(foreground.running_title.as_deref(), Some("Running agent"));
        assert_eq!(
            background.running_title.as_deref(),
            Some("Starting background agent")
        );
        assert_eq!(background.preview, ToolPreviewPolicy::Compact);
    }

    #[test]
    fn foreground_completion_exposes_the_exact_continuation_handle() {
        let run_id = "agent-opaque";
        let result = outcome_result(
            Ok(test_outcome(
                SubagentRunStatus::Completed,
                Some("Complete child report"),
                None,
            )),
            ToolPresentationOverride::default(),
            true,
        );

        assert!(result.content.starts_with(&format!(
            "Subagent {run_id} attempt 1 is completed (terminal)."
        )));
        assert!(result.content.contains(&format!("\"handle\":\"{run_id}\"")));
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
        for status in [
            SubagentRunStatus::Completed,
            SubagentRunStatus::Failed,
            SubagentRunStatus::Deadline,
            SubagentRunStatus::Stopped,
            SubagentRunStatus::Interrupted,
        ] {
            let mut outcome = test_outcome(
                status,
                Some("Complete child report\nwith evidence"),
                (status != SubagentRunStatus::Completed).then_some("Provider protocol failed"),
            );
            outcome.snapshot.attempt = 7;
            let result = outcome_result(Ok(outcome), ToolPresentationOverride::default(), true);
            assert!(
                result.content.starts_with(&format!(
                    "Subagent agent-opaque attempt 7 is {} (terminal).",
                    status.as_str()
                )),
                "{}",
                result.content
            );
            assert!(
                result
                    .content
                    .contains("send_subagent_message cannot resume")
            );
            assert!(result.content.contains(&format!(
                "\"operation\":{}",
                json!({"kind": "continue", "handle": "agent-opaque"})
            )));
            assert!(
                result
                    .content
                    .contains("Complete child report\nwith evidence")
            );
            assert_eq!(result.is_error, status != SubagentRunStatus::Completed);
            if result.is_error {
                assert!(result.content.contains("Provider protocol failed"));
            }
        }
    }

    #[test]
    fn terminal_recovery_uses_the_current_agent_input_shape() {
        let snapshot = test_outcome(SubagentRunStatus::Interrupted, None, None).snapshot;
        let note = terminal_status_note(&snapshot);
        let operation = note
            .split_once("\"operation\":")
            .expect("operation recovery")
            .1
            .split_once(" plus a new brief")
            .expect("required fields recovery")
            .0;
        let input: AgentInput = serde_json::from_value(json!({
            "operation": serde_json::from_str::<Value>(operation).expect("operation JSON"),
            "brief": {"objective": "Revalidate current workspace and verify the follow-up"},
            "description": "Verify follow-up"
        }))
        .expect("recovery follows the actual tool schema");
        assert!(
            matches!(input.operation, AgentOperation::Continue { handle } if handle == snapshot.id)
        );
        assert!(note.contains("retained conversation"));
        assert!(note.contains("No restart happens automatically"));
    }

    #[test]
    fn builtin_result_preserves_plain_text_findings() {
        let findings = "Confirmed the runtime edge\n\nQueued continuations retain their handle.\nEvidence: crates/mimir-cli/src/subagents/runs.rs, continue_handle reuses the retained child.";
        let mut outcome = test_outcome(SubagentRunStatus::Completed, Some(findings), None);

        for status in [SubagentRunStatus::Completed, SubagentRunStatus::Failed] {
            outcome.snapshot.status = status;
            let result = outcome_result(
                Ok(outcome.clone()),
                ToolPresentationOverride::default(),
                false,
            );

            assert!(result.content.starts_with(&format!(
                "Subagent agent-opaque attempt 1 is {} (terminal).",
                status.as_str()
            )));
            assert!(result.content.ends_with(findings));
            assert!(result.content.contains("continue_handle"));
            assert!(result.metadata.is_none());
            assert!(
                result
                    .metadata
                    .as_ref()
                    .and_then(|value| value.get(mimir_types::SUBAGENT_USAGE_METADATA_KEY))
                    .is_none(),
                "retrieval must not double-charge already claimed usage"
            );
        }
    }

    #[test]
    fn foreground_review_preserves_findings_without_changing_presentation() {
        let findings = "Changes requested: high severity.\nBroken continuation in crates/mimir-cli/src/subagents/runs.rs::continue_handle.\nImpact: continuation fails. Recommendation: preserve the handle.";
        let outcome = test_outcome(SubagentRunStatus::Completed, Some(findings), None);
        let result = outcome_result(Ok(outcome), ToolPresentationOverride::default(), true);
        assert!(result.content.ends_with(findings));
        let summary = result
            .presentation
            .and_then(|presentation| presentation.summary)
            .expect("presentation summary");
        assert_eq!(summary, "Map runtime contracts");
    }

    fn test_outcome(
        status: SubagentRunStatus,
        result: Option<&str>,
        error: Option<&str>,
    ) -> super::super::runs::SubagentOutcome {
        super::super::runs::SubagentOutcome {
            snapshot: super::super::runs::SubagentSnapshot {
                attempt: 1,
                id: "agent-opaque".to_string(),
                agent: "explore".to_string(),
                model: None,
                description: "Map runtime contracts".to_string(),

                continued: false,
                status,
                background: true,
                parent_invocation_id: None,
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
        }
    }

    fn wait_context(extensions: mimir_tools::Extensions) -> ToolContext {
        ToolContext {
            working_dir: std::env::current_dir().unwrap(),
            session_id: "wait-session".to_string(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            tool_call_id: None,
            invocation_id: None,
            invocation_deadline: None,
            session_mode: mimir_types::SessionMode::Build,
            tool_runtime: mimir_tools::ToolRuntimeState::new(),
            extensions,
        }
    }

    fn root_wait_context() -> (ToolContext, mimir_tools::BoundarySignal) {
        let extensions = mimir_tools::Extensions::default();
        let signal = mimir_tools::BoundarySignal::default();
        extensions.insert(signal.clone());
        (wait_context(extensions), signal)
    }

    #[test]
    fn get_subagent_result_schema_has_no_wait() {
        let tool = GetSubagentResultTool::new(SubagentRuns::new("schema", 1, |_| {}));
        let schema = tool.input_schema();
        assert_eq!(schema["required"], json!(["agent_id"]));
        assert!(schema.pointer("/properties/wait").is_none());
        assert!(schema.pointer("/properties/timeout_seconds").is_none());
        assert!(
            serde_json::from_value::<ResultInput>(json!({"agent_id": "agent-a", "wait": true}))
                .is_err(),
            "the removed parameter is rejected, not ignored"
        );
        let contract = tool.contract();
        assert_eq!(contract.examples, [r#"{"agent_id":"agent-3f8b2c"}"#]);
    }

    #[tokio::test]
    async fn wait_for_updates_returns_immediately_when_completion_pending() {
        let runs = SubagentRuns::new("wait-session", 1, |_| {});
        runs.insert_snapshot_for_test(
            test_outcome(SubagentRunStatus::Completed, None, None).snapshot,
        );
        let (context, _signal) = root_wait_context();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            WaitForUpdatesTool::new(runs.clone()).execute(json!({}), &context),
        )
        .await
        .expect("pending input returns without waiting");
        assert!(!result.is_error, "{}", result.content);
        assert!(
            result.content.contains("1 subagent completion"),
            "{}",
            result.content
        );
        assert!(
            runs.completion_is_pending("agent-opaque"),
            "the next boundary, not the wait, claims the completion"
        );
        assert!(
            WaitForUpdatesTool::new(runs).presentation(&json!({})).quiet,
            "a wait row shows only with details"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_updates_returns_on_steering_signal_and_times_out_otherwise() {
        let runs = SubagentRuns::new("wait-session", 1, |_| {});
        let tool = WaitForUpdatesTool::new(runs);
        let (context, signal) = root_wait_context();

        let timed_out = tool.execute(json!({"timeout_seconds": 5}), &context).await;
        assert!(!timed_out.is_error, "{}", timed_out.content);
        assert!(timed_out.content.contains("No updates arrived within 5s"));

        let waiting = tool.execute(json!({}), &context);
        tokio::pin!(waiting);
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        signal.signal(mimir_tools::BoundaryUpdate::Steering);
        let woke = waiting.await;
        assert!(woke.content.contains("user guidance"), "{}", woke.content);

        // A stale completion signal without claimable work does not end the wait.
        signal.mark_consumed(signal.generation());
        signal.signal(mimir_tools::BoundaryUpdate::SubagentCompletion);
        let stale = tool.execute(json!({"timeout_seconds": 1}), &context).await;
        assert!(
            stale.content.contains("No updates arrived"),
            "{}",
            stale.content
        );
    }

    #[tokio::test]
    async fn wait_for_updates_is_root_only_and_bounded() {
        let tool = WaitForUpdatesTool::new(SubagentRuns::new("wait-session", 1, |_| {}));
        let child = tool
            .execute(json!({}), &wait_context(mimir_tools::Extensions::default()))
            .await;
        assert!(child.is_error);
        assert!(child.content.contains("root agent"));
        let (context, _signal) = root_wait_context();
        for timeout in [0, 3601] {
            let result = tool
                .execute(json!({"timeout_seconds": timeout}), &context)
                .await;
            assert!(result.is_error, "{timeout}");
        }
        let cancelled = {
            context.cancel_token.cancel();
            tool.execute(json!({}), &context).await
        };
        assert!(cancelled.is_error);
        assert!(cancelled.content.contains("Stopped waiting"));
    }

    #[tokio::test]
    async fn wait_for_updates_returns_on_wake_notice() {
        let tool = WaitForUpdatesTool::new(SubagentRuns::new("wait-session", 1, |_| {}));
        let (context, signal) = root_wait_context();
        let notices = crate::runtime::notices::SessionNotices::new(signal);
        context.extensions.insert(notices.clone());
        let notice = |key: &str, wake| crate::runtime::notices::PluginNotice {
            name: "Tracker".to_string(),
            key: key.to_string(),
            title: "Task changed".to_string(),
            body: String::new(),
            wake,
        };

        let waiting = tool.execute(json!({"timeout_seconds": 60}), &context);
        tokio::pin!(waiting);
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        notices.post("tracker", notice("status", false)).unwrap();
        tokio::task::yield_now().await;
        assert!(
            futures::poll!(waiting.as_mut()).is_pending(),
            "status notices wait for the next boundary"
        );
        notices.post("tracker", notice("review", true)).unwrap();
        let woke = tokio::time::timeout(std::time::Duration::from_secs(1), waiting)
            .await
            .expect("a wake notice ends the wait");
        assert!(
            woke.content.contains("1 plugin wake notice"),
            "{}",
            woke.content
        );
        assert_eq!(
            notices.take().len(),
            2,
            "the boundary, not the wait, claims notices"
        );
    }
}
