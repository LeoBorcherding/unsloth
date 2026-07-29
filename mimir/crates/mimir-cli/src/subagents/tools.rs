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

    fn background_receipt(status: &str, run_id: &str) -> String {
        format!(
            "Background subagent is {status} with ID {run_id}. While queued or running, it exclusively owns its stated assignment; do not perform it directly or redelegate overlapping work. Continue only substantial concrete non-overlapping work. If no such work existed at launch, background mode was the wrong choice; do not invent filler. If real parent work later runs out and the next step depends on this child, one dependency-boundary wait is allowed. Takeover is permitted after failure or stopped status; after completion, integration and verification are permitted. You will be notified when it finishes; do not poll or sleep."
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
                    "description": "Subagent type, such as agent, explore, or a configured custom name. Select one only after delegation provides clear leverage over direct parent work."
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
                    "description": "Choose true only when a substantial concrete non-overlapping parent track can continue. Do not use background merely to start a child before waiting; use false at a dependency boundary after delegation clears the leverage gate."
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
            "Capability: starts one session-scoped child with a fresh conversation and the same working tree. Direct parent execution is the default. Delegation is an escalation, not the default: launch only when expected leverage clearly outweighs fresh-context cold-start, repeated discovery, coordination latency, and integration cost. Valid leverage comes from at least one of: substantial independent work that can run concurrently; broad or high-volume investigation whose noisy intermediate output can be compressed into a concise result; or specialist instructions or tool restrictions that materially improve the outcome. Being self-contained, multi-step, or matched by an available agent description is not sufficient. Keep focused find/read/edit/test sequences, single-area changes, tightly coupled or rapidly iterative work, and work requiring shared evolving context in the parent. Put every required goal, constraint, path, and verification step in task because the child does not inherit the parent transcript. Choose foreground only when a substantial delegated track clears this leverage gate and its result determines the parent's next useful action. Choose background only when the parent has substantial concrete non-overlapping work or multiple independent tracks can progress concurrently. Do not launch a background child merely to wait for it; if no such parent work exists, use foreground only when delegation still clears the leverage gate, otherwise work directly. After a successful background launch, the queued or running child exclusively owns its stated assignment: the parent must not perform it directly or redelegate overlapping work and may continue only concrete non-overlapping work. Background completion arrives automatically, so never invent filler work, poll, or sleep while waiting. Do not finalize result-dependent work until required results are incorporated; optional work may finish in a later automatic turn. If the child fails or is stopped, the parent may take over or redelegate its assignment; after completion, the parent may integrate its result and verify the completed work. Choose the best-matching existing definition; use built-in explore for broad or high-volume read-only investigation, or agent for substantial implementation only when no configured specialist is a better match. The selected definition owns any model or reasoning override; otherwise the child inherits the parent's provider/model and session reasoning. Mimir owns the child execution timeout: the agent definition or user default supplies the trusted ceiling, and bounded parents clamp it to preserve a parent integration reserve.",
            &[
                r#"{"agent":"explore","task":"Survey authentication entry points across all workspace crates, trace cross-crate call paths, and return only concrete file and symbol citations. Do not modify files.","description":"Survey auth architecture","run_in_background":false}"#,
                r#"{"agent":"agent","task":"Delegated child track: refactor the independent crates/auth validation module and its focused tests. Run validation-focused tests; do not modify crates/auth/README.md. Independent parent track: update crates/auth/README.md from the already-approved design.","description":"Refactor auth validation","run_in_background":true}"#,
            ],
            "If the agent name is unknown, choose one from the returned available list. Do not add launch-time model or reasoning fields; select an existing configured definition and let Mimir resolve its settings. In Plan Mode, choose explore or another catalog entry whose complete toolset is read-only. After a successful background launch, keep its returned ID and honor the child's exclusive ownership while it is queued or running. Continue the named substantial non-overlapping parent track; only after that real track naturally runs out may one dependency-boundary wait replace further progress. Takeover or redelegation is permitted after failure or stopped status; completion permits integration and verification.",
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
        outcome_result(outcome, presentation)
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
            "Capability: returns the full retained output for a background subagent ID. Use it after an automatic completion only when the typed preview says it was truncated and the missing detail is needed. With wait=false (the default), a non-terminal run returns one status snapshot without blocking. With wait=true, one call may synchronize at a dependency boundary after the parent has exhausted concrete non-overlapping work and its next step depends on the child; cancelling that wait leaves the background subagent running. A terminal response explicitly states completed, failed, or stopped before the retained result or error. Foreground agent calls already return their result directly. A successful terminal retrieval consumes the redundant automatic follow-up while retaining the result for later recovery. Do not wait immediately after launch while concrete non-overlapping work remains, poll repeatedly, or pair this tool with sleeps.",
            &[
                r#"{"agent_id":"agent-3f8b2c"}"#,
                r#"{"agent_id":"agent-3f8b2c","wait":true}"#,
            ],
            "For an unknown ID, use the exact agent_id from the launch result or completion notification. If the run is still queued or running with wait=false, continue only concrete non-overlapping work and rely on its notification rather than polling. Once no concrete non-overlapping work remains, a single wait=true call is valid when progress depends on that result. After a successful terminal retrieval, do not call again unless the prior output was compacted or unavailable. Failed and stopped runs are terminal and cannot be resumed.",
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
                    outcome_result(Ok(outcome), Self::result_presentation())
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
                outcome_result(result, self.presentation_for_id(&input.agent_id))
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
) -> ToolResult {
    match outcome {
        Ok(outcome) if outcome.snapshot.status == SubagentStatus::Completed => {
            let presentation = presentation
                .with_summary(&outcome.snapshot.description)
                .with_subagent(outcome.snapshot.presentation());
            let result = outcome.result.unwrap_or_default();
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
    fn subagent_contracts_define_delegation_ownership() {
        let runs = SubagentRuns::new("contract-test", 1, |_| {});
        let launch = AgentTool::new(runs.clone()).contract();
        assert!(launch.usage.contains("fresh conversation"));
        assert!(launch.usage.contains("same working tree"));
        assert!(
            launch
                .usage
                .contains("never invent filler work, poll, or sleep")
        );
        assert!(
            launch
                .usage
                .contains("Background completion arrives automatically")
        );
        assert!(
            launch
                .usage
                .contains("Do not finalize result-dependent work")
        );
        assert!(launch.recovery.contains("In Plan Mode"));
        assert!(launch.usage.contains("integration reserve"));
        assert!(
            launch
                .usage
                .contains("queued or running child exclusively owns its stated assignment")
        );
        assert!(
            launch
                .usage
                .contains("must not perform it directly or redelegate overlapping work")
        );
        assert!(
            launch
                .usage
                .contains("may continue only concrete non-overlapping work")
        );
        assert!(launch.usage.contains("child fails or is stopped"));
        assert!(
            launch
                .usage
                .contains("integrate its result and verify the completed work")
        );
        let background_example = launch
            .examples
            .iter()
            .find(|example| example.contains(r#""run_in_background":true"#))
            .expect("background example");
        assert!(background_example.contains("Delegated child track:"));
        assert!(background_example.contains("Independent parent track:"));
        assert!(
            launch
                .usage
                .contains("Direct parent execution is the default")
        );
        assert!(
            launch
                .usage
                .contains("Delegation is an escalation, not the default")
        );
        assert!(launch.usage.contains("cold-start"));
        assert!(launch.usage.contains("integration cost"));
        assert!(launch.usage.contains("Being self-contained, multi-step"));
        assert!(
            launch
                .usage
                .contains("Do not launch a background child merely to wait")
        );
        assert!(
            launch
                .usage
                .contains("focused find/read/edit/test sequences")
        );

        let result = GetSubagentResultTool::new(runs.clone()).contract();
        assert!(result.usage.contains("full retained output"));
        assert!(
            result
                .usage
                .contains("cancelling that wait leaves the background subagent running")
        );
        assert!(result.usage.contains("one call may synchronize"));
        assert!(
            result
                .usage
                .contains("exhausted concrete non-overlapping work")
        );
        assert!(
            result
                .recovery
                .contains("continue only concrete non-overlapping work")
        );
        assert!(
            result
                .recovery
                .contains("do not call again unless the prior output was compacted")
        );

        let steering = SendSubagentMessageTool::new(runs).contract();
        assert!(steering.usage.contains("does not cancel active work"));
        assert!(
            steering
                .usage
                .contains("queued or terminal runs cannot be steered")
        );
    }

    #[test]
    fn background_launch_receipt_transfers_assignment_ownership() {
        let receipt = AgentTool::background_receipt("queued", "agent-3f8b2c");

        assert!(receipt.contains("exclusively owns its stated assignment"));
        assert!(receipt.contains("do not perform it directly or redelegate overlapping work"));
        assert!(receipt.contains("only substantial concrete non-overlapping work"));
        assert!(receipt.contains("background mode was the wrong choice"));
        assert!(receipt.contains("do not invent filler"));
        assert!(receipt.contains("real parent work later runs out"));
        assert!(receipt.contains("one dependency-boundary wait"));
        assert!(receipt.contains("after failure or stopped status"));
        assert!(receipt.contains("after completion, integration and verification are permitted"));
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
        );
        let failed = outcome_result(
            Ok(test_outcome(
                SubagentStatus::Failed,
                None,
                Some("Provider protocol failed"),
            )),
            GetSubagentResultTool::result_presentation(),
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
