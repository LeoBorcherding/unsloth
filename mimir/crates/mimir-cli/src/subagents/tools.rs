//! Model-facing tools for launching and controlling Mimir subagents.

use cersei_tools::{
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
    agent: String,
    task: String,
    description: String,
    run_in_background: bool,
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

    fn background_receipt(status: &str, run_id: &str, resolution_note: Option<&str>) -> String {
        let note = resolution_note.map_or(String::new(), |note| format!("{note} "));
        format!(
            "{note}Background subagent is {status} with ID {run_id}. While queued or running, it owns its stated assignment; do not perform the same work concurrently. Completion arrives automatically, so do not poll or sleep. If the next step depends on the child, use one `get_subagent_result` call with `wait=true`; otherwise continue independent work. After completion, integrate and verify the result."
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

#[async_trait::async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        AGENT_TOOL_NAME
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Agent
    }

    fn presentation(&self, input: &Value) -> ToolPresentation {
        Self::execution_presentation(
            input
                .get("run_in_background")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        )
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "description": "Subagent type, such as agent, explore, or a configured custom name. Subagents are opt-in: select one only when the user explicitly asks for a subagent or an active skill explicitly requires delegation."
                },
                "task": {
                    "type": "string",
                    "description": "Self-contained task and all context the fresh subagent needs."
                },
                "description": {
                    "type": "string",
                    "description": "Short 3-5 word activity label shown in the TUI."
                },
                "run_in_background": {
                    "type": "boolean",
                    "description": "Whether to return immediately while the child continues. Use false to wait for the child's result."
                }
            },
            "required": ["agent", "task", "description", "run_in_background"],
            "additionalProperties": false
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn contract(&self) -> ToolContract {
        explicit_contract(
            self,
            "Launch a fresh-context Mimir subagent.",
            "Capability: starts one session-scoped child with a fresh conversation and the same working tree. Subagents are strictly opt-in: do not call this tool unless the user explicitly asks for a subagent or an active skill explicitly requires delegation. Tool availability, an agent description, task complexity, or possible parallelism is not authorization; otherwise work directly. Once authorized, put every required goal, constraint, path, and verification step in task because the child does not inherit the parent transcript. Use the agent named by the user or skill; if none was named, choose the matching available definition. With run_in_background=false, wait for and return the child result. With run_in_background=true, return immediately and rely on automatic completion notification. A queued or running background child owns its assignment, so do not duplicate that work or finalize dependent work before incorporating its result. The selected definition owns any model or reasoning override; otherwise the child inherits the parent connection and reasoning. Mimir allocates the child timeout.",
            &[
                r#"{"agent":"explore","task":"Trace authentication entry points and return concrete file and symbol citations. Do not modify files.","description":"Trace auth flow","run_in_background":false}"#,
                r#"{"agent":"agent","task":"Refactor crates/auth/src/validation.rs and run its focused tests.","description":"Refactor auth validation","run_in_background":true}"#,
            ],
            "If an agent name is unknown, use one from the returned available list. Do not add launch-time model or reasoning fields. In Plan Mode, choose a Plan-eligible definition. Keep a background run's returned ID, do not duplicate its assignment while active, and integrate its completion before dependent work. Takeover is permitted only after failure or stopped status.",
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
        if input.agent.trim().is_empty()
            || input.task.trim().is_empty()
            || input.description.trim().is_empty()
        {
            return contract_error("agent, task, and description must not be empty")
                .with_presentation(presentation);
        }
        let resolution_note = (!self
            .runs
            .types()
            .iter()
            .any(|agent_type| agent_type.name.eq_ignore_ascii_case(&input.agent)))
        .then(|| {
            format!(
                "Unknown subagent type '{}'; using the general-purpose 'agent' type.",
                input.agent
            )
        });
        let request = SubagentRequest {
            agent: input.agent,
            task: input.task,
            description: input.description,
            run_in_background: input.run_in_background,
            parent_invocation_deadline: ctx.invocation_deadline,
            parent_tool_call_id: ctx.tool_call_id.clone(),
            plan_mode: ctx.session_mode == cersei_types::SessionMode::Plan,
        };
        let run_id = match self.runs.launch_request(request) {
            Ok(run_id) => run_id,
            Err(error) => return contract_error(error).with_presentation(presentation),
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
            return ToolResult::success(Self::background_receipt(
                status,
                &run_id,
                resolution_note.as_deref(),
            ))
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
        outcome_result(outcome, presentation, resolution_note.as_deref())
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
                "agent_id": {"type": "string", "description": "ID returned by the agent tool."},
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
            "Capability: returns the full retained output for a background subagent ID. With wait=false (the default), an active run returns one status snapshot without blocking. With wait=true, the call waits for terminal status; cancelling the wait leaves the child running. Foreground launches already return their result directly, and background completion is announced automatically. Retrieve after completion when the preview was truncated, or wait once when the next step requires the active child's result. Do not poll repeatedly or pair this tool with sleeps.",
            &[
                r#"{"agent_id":"agent-3f8b2c"}"#,
                r#"{"agent_id":"agent-3f8b2c","wait":true}"#,
            ],
            "Use the exact agent_id from the launch result or completion notification. A successful terminal retrieval consumes the redundant automatic follow-up while retaining the result for later recovery. Do not retrieve again unless prior output was compacted or unavailable. Failed and stopped runs are terminal and cannot be resumed.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: ResultInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid result input: {error}")),
        };
        if !input.wait {
            return match self.runs.outcome(&input.agent_id) {
                Ok(Some(outcome)) => {
                    self.runs.claim_completion(&input.agent_id);
                    outcome_result(Ok(outcome), Self::result_presentation(), None)
                }
                Ok(None) => {
                    let snapshot = self.runs.snapshot(&input.agent_id);
                    match snapshot {
                        Some(snapshot) => ToolResult::success(format!(
                            "Subagent {} is {}: {} ({}s remaining, phase {}, {} tool uses).",
                            input.agent_id,
                            snapshot.status.label(),
                            snapshot.activity,
                            snapshot.remaining.as_secs(),
                            snapshot.phase,
                            snapshot.tool_uses
                        ))
                        .with_presentation(Self::status_presentation(&snapshot)),
                        None => contract_error(format!("Unknown subagent '{}'", input.agent_id))
                            .with_presentation(Self::result_presentation()),
                    }
                }
                Err(error) => contract_error(error).with_presentation(Self::result_presentation()),
            };
        }
        tokio::select! {
            result = self.runs.wait(&input.agent_id) => {
                if result.is_ok() {
                    self.runs.claim_completion(&input.agent_id);
                }
                outcome_result(result, self.presentation_for_id(&input.agent_id), None)
            }
            () = invocation_deadline(ctx.invocation_deadline) => {
                ToolResult::error("Stopped waiting at the parent invocation deadline; the background subagent is still running")
                    .with_presentation(self.presentation_for_id(&input.agent_id))
            }
            () = ctx.cancel_token.cancelled() => {
                ToolResult::error("Stopped waiting; the background subagent is still running")
                    .with_presentation(self.presentation_for_id(&input.agent_id))
            }
        }
    }
}

async fn invocation_deadline(deadline: Option<cersei_tools::InvocationDeadline>) {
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
                "agent_id": {"type": "string", "description": "Running subagent ID."},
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
            "Steer a running subagent at its next safe boundary.",
            "Capability: adds material facts, constraints, or corrected direction to one running child. The guidance enters its fresh conversation after the current model or tool phase and does not cancel active work. Send a concise, self-contained message only when new information changes the task. This tool does not launch, stop, or resume a subagent, and queued or terminal runs cannot be steered.",
            &[
                r#"{"agent_id":"agent-3f8b2c","message":"Keep the public API unchanged and run the auth integration test before returning."}"#,
            ],
            "Use the exact agent_id from the launch result. Wait until a queued run becomes running before steering it. Empty messages, terminal runs, and runs already preparing their final response reject guidance; incorporate the information in the parent task instead of retrying indefinitely.",
        )
    }

    async fn execute(&self, input: Value, _ctx: &ToolContext) -> ToolResult {
        let input: MessageInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return contract_error(format!("Invalid message input: {error}")),
        };
        if input.message.trim().is_empty() {
            return contract_error("message must not be empty");
        }
        match self.runs.steer(&input.agent_id, input.message) {
            Ok(()) => {
                ToolResult::success(format!("Guidance queued for subagent {}.", input.agent_id))
                    .with_presentation(self.presentation_for_id(&input.agent_id))
            }
            Err(error) => {
                contract_error(error).with_presentation(self.presentation_for_id(&input.agent_id))
            }
        }
    }
}

fn outcome_result(
    outcome: Result<super::runs::SubagentOutcome, String>,
    presentation: ToolPresentation,
    resolution_note: Option<&str>,
) -> ToolResult {
    match outcome {
        Ok(outcome) if outcome.snapshot.status == SubagentStatus::Completed => {
            let presentation = presentation
                .with_summary(&outcome.snapshot.description)
                .with_subagent(outcome.snapshot.presentation());
            let result = outcome.result.unwrap_or_default();
            let result = resolution_note.map_or(result.clone(), |note| {
                if result.is_empty() {
                    note.to_string()
                } else {
                    format!("{note}\n\n{result}")
                }
            });
            ToolResult::success(result).with_presentation(presentation)
        }
        Ok(outcome) => {
            let presentation = presentation
                .with_summary(&outcome.snapshot.description)
                .with_subagent(outcome.snapshot.presentation());
            let error = outcome
                .error
                .unwrap_or_else(|| "No additional error detail was returned.".to_string());
            ToolResult::error(error).with_presentation(presentation)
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
    fn agent_input_rejects_launch_owned_configuration() {
        for (field, value) in [
            ("model", json!("sonnet")),
            ("reasoning_level", json!("high")),
            ("timeout_seconds", json!(120)),
        ] {
            let mut input = json!({
                "agent": "explore",
                "task": "Trace the runtime budget path.",
                "description": "Trace runtime budget",
                "run_in_background": false,
            });
            input[field] = value;
            assert!(
                serde_json::from_value::<AgentInput>(input).is_err(),
                "{field} must remain definition-owned"
            );
        }

        let schema = AgentTool::new(SubagentRuns::new("schema-test", 1, |_| {})).input_schema();
        for field in ["model", "reasoning_level", "timeout_seconds"] {
            assert!(schema.pointer(&format!("/properties/{field}")).is_none());
        }
    }

    #[test]
    fn agent_input_requires_an_explicit_execution_choice() {
        let input = json!({
            "agent": "explore",
            "task": "Trace the runtime budget path.",
            "description": "Trace runtime budget",
        });

        assert!(serde_json::from_value::<AgentInput>(input).is_err());
        let schema = AgentTool::new(SubagentRuns::new("schema-test", 1, |_| {})).input_schema();
        let required = schema["required"]
            .as_array()
            .expect("agent schema should declare required fields");
        assert!(required.contains(&json!("run_in_background")));
        assert!(
            schema
                .pointer("/properties/run_in_background/default")
                .is_none()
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
    fn subagent_contracts_enforce_opt_in_launches_and_define_lifecycle() {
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
                    "same working tree",
                    "Subagents are strictly opt-in",
                    "do not call this tool unless the user explicitly asks",
                    "active skill explicitly requires delegation",
                    "is not authorization; otherwise work directly",
                    "child does not inherit the parent transcript",
                    "run_in_background=false",
                    "run_in_background=true",
                    "do not duplicate that work",
                    "finalize dependent work before incorporating its result",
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
                    "queued or terminal runs cannot be steered",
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
    fn background_launch_receipt_states_only_active_run_lifecycle() {
        let receipt = AgentTool::background_receipt("queued", "agent-3f8b2c", None);

        assert!(receipt.contains("owns its stated assignment"));
        assert!(receipt.contains("do not perform the same work concurrently"));
        assert!(receipt.contains("Completion arrives automatically"));
        assert!(receipt.contains("do not poll or sleep"));
        assert!(receipt.contains("one `get_subagent_result` call"));
        assert!(receipt.contains("After completion, integrate and verify the result"));
        assert!(!receipt.contains("background mode was the wrong choice"));
        assert!(!receipt.contains("clear leverage"));
    }

    #[test]
    fn unknown_type_receipt_explains_general_purpose_fallback() {
        let receipt = AgentTool::background_receipt(
            "running",
            "agent-test",
            Some("Unknown subagent type 'mystery'; using the general-purpose 'agent' type."),
        );

        assert!(receipt.starts_with("Unknown subagent type 'mystery'"));
        assert!(receipt.contains("Background subagent is running"));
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
    fn terminal_outcomes_state_status_before_preserving_full_result() {
        let completed = outcome_result(
            Ok(test_outcome(
                SubagentStatus::Completed,
                Some("Complete child report\nwith evidence"),
                None,
            )),
            GetSubagentResultTool::result_presentation(),
            None,
        );
        let failed = outcome_result(
            Ok(test_outcome(
                SubagentStatus::Failed,
                None,
                Some("Provider protocol failed"),
            )),
            GetSubagentResultTool::result_presentation(),
            None,
        );

        assert_eq!(completed.content, "Complete child report\nwith evidence");
        assert!(!completed.is_error);
        assert_eq!(failed.content, "Provider protocol failed");
        assert!(failed.is_error);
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
                description: "Map runtime contracts".to_string(),
                status,
                background: true,
                parent_tool_call_id: None,
                turns: 3,
                timeout: std::time::Duration::from_mins(30),
                remaining: std::time::Duration::from_mins(15),
                phase: "implement".to_string(),
                tool_uses: 4,
                tokens: 1_024,
                context_percent: 8.0,
                compactions: 0,
                elapsed: std::time::Duration::from_secs(2),
                activity: "reading".to_string(),
            },
            result: result.map(ToOwned::to_owned),
            error: error.map(ToOwned::to_owned),
            changed_files: Vec::new(),
        }
    }
}
