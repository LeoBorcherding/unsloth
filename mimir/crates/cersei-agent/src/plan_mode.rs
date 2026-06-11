//! Owns the SDK plan-mode contract.
//!
//! Plan mode is intentionally opinionated: the model may investigate with
//! read-only tools, maintain planning todos, and must finish by invoking
//! `SubmitPlan`.

use cersei_tools::permissions::PermissionRequest;
use cersei_tools::{PermissionLevel, Tool, ToolContext, ToolUseScope};

use crate::{Agent, SessionMode, ToolCallRecord};

/// First non-submit activity count where plan mode asks the model to wrap up.
const PLAN_ACTIVITY_NUDGE_TOOL_CALLS: usize = 15;
/// Second non-submit activity count where plan mode asks for a final decision.
const PLAN_ACTIVITY_STRONG_NUDGE_TOOL_CALLS: usize = 30;

const PLAN_MODE_SYSTEM_INSTRUCTIONS: &str = r"You are in SDK Plan Mode.

Goal: produce a decision-complete implementation plan before changing files.

Allowed work:
- Use visible read/search/docs/skills tools when they are needed to ground the plan.
- Use TodoWrite to track non-trivial planning work when useful.
- Do not edit files, run shell commands, mutate state, or start implementation.

Workflow:
1. Gather only the context needed to make a reliable plan. For repository changes, inspect the relevant local code, tests, docs, and existing patterns.
2. If important information cannot be discovered, state the assumption you are making in the plan and choose the safest practical default.
3. When ready, call SubmitPlan. Do not present the final plan as plain prose.

SubmitPlan requirements:
- Include proposal tabs titled Requirements, Technical Design, and Testing.
- Technical Design must name concrete files, modules, APIs, data flows, or code symbols found during exploration.
- Requirements or Technical Design must list explicit assumptions when the plan depends on undiscoverable information.
- Include 2-5 meaningful delivery_plan stages.
- The final plan must not contain unresolved questions.";

/// Enforces the SDK plan-mode rules.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlanModeContract;

impl PlanModeContract {
    /// Creates the fixed plan-mode contract.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Returns the built-in system instructions for plan mode.
    #[must_use]
    pub const fn system_instructions(self) -> &'static str {
        PLAN_MODE_SYSTEM_INSTRUCTIONS
    }

    /// Returns whether `tool` should be visible for `mode`.
    #[must_use]
    pub fn tool_visible(self, mode: SessionMode, tool: &dyn Tool) -> bool {
        if !tool.is_available() {
            return false;
        }

        match mode {
            SessionMode::Default => tool.use_scope() == ToolUseScope::AllModes,
            SessionMode::Plan => self.plan_tool_visible(tool),
        }
    }

    /// Returns the plan-mode denial reason for a model-origin tool request.
    #[must_use]
    pub fn model_tool_denial(
        self,
        ctx: &ToolContext,
        request: &PermissionRequest,
    ) -> Option<String> {
        if !ctx.tool_runtime.is_plan_mode(&ctx.session_id) {
            return None;
        }

        if request.tool_name == cersei_tools::tool_names::EXIT_PLAN_MODE {
            return Some(
                "ExitPlanMode cannot be used by the model while plan mode is active; submit a best-effort plan with explicit assumptions"
                    .to_string(),
            );
        }

        if is_plan_execute_exception(request.tool_name.as_str()) {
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

    /// Returns the next stop action required by the plan-mode contract.
    #[must_use]
    pub(crate) fn stop_action(
        self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
    ) -> Option<PlanModeStopAction> {
        if agent.mode() != SessionMode::Plan {
            return None;
        }
        if !agent_has_submit_plan(agent) {
            return None;
        }

        if has_successful_submit_plan(tool_calls) {
            return Some(PlanModeStopAction::Break);
        }

        Some(PlanModeStopAction::Continue(PlanModeNudge::Submit))
    }

    /// Returns the action required after a model-origin tool batch.
    #[must_use]
    pub(crate) fn after_tool_use_action(
        self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        progress: &mut PlanModeProgress,
    ) -> Option<PlanModeStopAction> {
        if agent.mode() != SessionMode::Plan {
            return None;
        }
        if !agent_has_submit_plan(agent) {
            return None;
        }

        if has_successful_submit_plan(tool_calls) {
            return Some(PlanModeStopAction::Break);
        }

        progress
            .activity_nudge(non_submit_plan_tool_call_count(tool_calls))
            .map(PlanModeStopAction::Continue)
    }

    fn plan_tool_visible(self, tool: &dyn Tool) -> bool {
        if matches!(
            tool.name(),
            cersei_tools::tool_names::ENTER_PLAN_MODE | cersei_tools::tool_names::EXIT_PLAN_MODE
        ) {
            return false;
        }

        is_plan_execute_exception(tool.name())
            || matches!(
                tool.permission_level(),
                PermissionLevel::None | PermissionLevel::ReadOnly
            )
    }
}

/// Tracks which plan-mode nudges have already been sent.
#[derive(Debug, Default)]
pub(crate) struct PlanModeProgress {
    activity_nudge_sent: bool,
    strong_activity_nudge_sent: bool,
}

impl PlanModeProgress {
    fn activity_nudge(&mut self, non_submit_tool_calls: usize) -> Option<PlanModeNudge> {
        if non_submit_tool_calls >= PLAN_ACTIVITY_STRONG_NUDGE_TOOL_CALLS
            && !self.strong_activity_nudge_sent
        {
            self.activity_nudge_sent = true;
            self.strong_activity_nudge_sent = true;
            return Some(PlanModeNudge::ActivityStrong);
        }

        if non_submit_tool_calls >= PLAN_ACTIVITY_NUDGE_TOOL_CALLS && !self.activity_nudge_sent {
            self.activity_nudge_sent = true;
            return Some(PlanModeNudge::Activity);
        }

        None
    }
}

/// A retry nudge required by the plan-mode contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanModeNudge {
    Submit,
    Activity,
    ActivityStrong,
}

impl PlanModeNudge {
    /// Returns the system text for this nudge.
    #[must_use]
    pub(crate) const fn system_message(self) -> &'static str {
        match self {
            Self::Submit => {
                "[system] Plan Mode: you stopped without calling SubmitPlan. Call SubmitPlan with Requirements, Technical Design, and Testing tabs and 2-5 delivery_plan stages. If information is undiscoverable, include explicit assumptions in the plan instead of asking the user."
            }
            Self::Activity => {
                "[system] Plan Mode: you have made 15 non-submit planning tool calls. If you have enough evidence, wrap up with SubmitPlan; otherwise do only the targeted read/search needed to finish."
            }
            Self::ActivityStrong => {
                "[system] Plan Mode: you have made 30 non-submit planning tool calls. Call SubmitPlan now with explicit assumptions for any undiscoverable information."
            }
        }
    }

    /// Returns the status text for this nudge.
    #[must_use]
    pub(crate) const fn status(self) -> &'static str {
        match self {
            Self::Submit => "Plan Mode: nudging SubmitPlan",
            Self::Activity => "Plan Mode: nudging plan wrap-up",
            Self::ActivityStrong => "Plan Mode: strongly nudging plan submission",
        }
    }
}

/// The next stop decision for plan mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanModeStopAction {
    Break,
    Continue(PlanModeNudge),
}

fn is_plan_execute_exception(name: &str) -> bool {
    matches!(
        name,
        cersei_tools::tool_names::ENTER_PLAN_MODE
            | cersei_tools::tool_names::TODO_WRITE
            | cersei_tools::tool_names::SUBMIT_PLAN
    )
}

fn has_successful_submit_plan(tool_calls: &[ToolCallRecord]) -> bool {
    tool_calls.iter().any(|tool_call| {
        tool_call.name == cersei_tools::tool_names::SUBMIT_PLAN && !tool_call.is_error
    })
}

fn agent_has_submit_plan(agent: &Agent) -> bool {
    agent
        .tools
        .iter()
        .any(|tool| tool.name() == cersei_tools::tool_names::SUBMIT_PLAN)
}

fn non_submit_plan_tool_call_count(tool_calls: &[ToolCallRecord]) -> usize {
    tool_calls
        .iter()
        .filter(|tool_call| tool_call.name != cersei_tools::tool_names::SUBMIT_PLAN)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::permissions::{AllowAll, PermissionGrantStore, PermissionTarget};
    use cersei_tools::{CostTracker, Extensions, ToolCategory, ToolResult};
    use serde_json::json;
    use std::sync::Arc;
    use std::time::Duration;

    struct NoopProvider;
    struct TestReadTool;
    struct TestWriteTool;
    struct TestPlanOnlyTool;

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
    impl Tool for TestReadTool {
        fn name(&self) -> &str {
            "TestRead"
        }

        fn description(&self) -> &str {
            "read"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &str {
            "TestWrite"
        }

        fn description(&self) -> &str {
            "write"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    #[async_trait]
    impl Tool for TestPlanOnlyTool {
        fn name(&self) -> &str {
            "PlanOnlyRead"
        }

        fn description(&self) -> &str {
            "plan only"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn use_scope(&self) -> ToolUseScope {
            ToolUseScope::PlanOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("ok")
        }
    }

    fn plan_agent() -> Agent {
        plan_agent_in(std::env::temp_dir())
    }

    fn plan_agent_in(cwd: impl Into<std::path::PathBuf>) -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .working_dir(cwd)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(SessionMode::Plan);
        agent
    }

    fn tool_call(name: &str, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: name.to_string(),
            id: format!("{name}-1"),
            input: serde_json::Value::Null,
            result: String::new(),
            is_error,
            duration: Duration::ZERO,
        }
    }

    fn plan_mode_ctx() -> ToolContext {
        let tool_runtime = cersei_tools::ToolRuntimeState::new();
        tool_runtime.set_plan_mode("plan-session", true);
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "plan-session".into(),
            permission_scope_id: "plan-scope".into(),
            cancel_token: tokio_util::sync::CancellationToken::new(),
            permissions: Arc::new(AllowAll),
            permission_grants: PermissionGrantStore::new(),
            task_store: cersei_tools::tasks::TaskStore::new(),
            tool_runtime,
            cost_tracker: Arc::new(CostTracker::new()),
            mcp_manager: None,
            extensions: Extensions::default(),
        }
    }

    fn permission_request_for(tool_name: &str, level: PermissionLevel) -> PermissionRequest {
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
    fn plan_contract_filters_visible_tools_by_mode() {
        let contract = PlanModeContract::new();
        let enter_plan_mode = cersei_tools::plan_mode::EnterPlanModeTool;
        let exit_plan_mode = cersei_tools::plan_mode::ExitPlanModeTool;

        assert!(contract.tool_visible(SessionMode::Default, &TestReadTool));
        assert!(!contract.tool_visible(SessionMode::Default, &TestPlanOnlyTool));
        assert!(contract.tool_visible(SessionMode::Plan, &TestReadTool));
        assert!(contract.tool_visible(SessionMode::Plan, &TestPlanOnlyTool));
        assert!(!contract.tool_visible(SessionMode::Plan, &TestWriteTool));
        assert!(!contract.tool_visible(SessionMode::Plan, &enter_plan_mode));
        assert!(!contract.tool_visible(SessionMode::Plan, &exit_plan_mode));
    }

    #[test]
    fn plan_contract_denies_model_write_and_exit_but_allows_plan_submit() {
        let ctx = plan_mode_ctx();
        let contract = PlanModeContract::new();

        assert!(
            contract
                .model_tool_denial(
                    &ctx,
                    &permission_request_for(
                        cersei_tools::tool_names::SUBMIT_PLAN,
                        PermissionLevel::Execute,
                    ),
                )
                .is_none()
        );
        assert!(
            contract
                .model_tool_denial(
                    &ctx,
                    &permission_request_for("TestWrite", PermissionLevel::Write),
                )
                .is_some()
        );
        assert!(
            contract
                .model_tool_denial(
                    &ctx,
                    &permission_request_for(
                        cersei_tools::tool_names::EXIT_PLAN_MODE,
                        PermissionLevel::None,
                    ),
                )
                .is_some()
        );
    }

    #[test]
    fn plan_contract_nudges_submit_on_model_stop_without_submit_plan() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::READ, false)];

        let action = PlanModeContract::new().stop_action(&agent, &tool_calls);
        assert_eq!(
            action,
            Some(PlanModeStopAction::Continue(PlanModeNudge::Submit))
        );

        let action = PlanModeContract::new().stop_action(&agent, &tool_calls);
        assert_eq!(
            action,
            Some(PlanModeStopAction::Continue(PlanModeNudge::Submit))
        );
    }

    #[test]
    fn plan_contract_nudges_after_activity_thresholds() {
        let agent = plan_agent();
        let mut progress = PlanModeProgress::default();
        let mut tool_calls = (0..PLAN_ACTIVITY_NUDGE_TOOL_CALLS)
            .map(|_| tool_call(cersei_tools::tool_names::READ, false))
            .collect::<Vec<_>>();

        let action =
            PlanModeContract::new().after_tool_use_action(&agent, &tool_calls, &mut progress);
        assert_eq!(
            action,
            Some(PlanModeStopAction::Continue(PlanModeNudge::Activity))
        );

        let action =
            PlanModeContract::new().after_tool_use_action(&agent, &tool_calls, &mut progress);
        assert_eq!(action, None);

        tool_calls.extend(
            (0..(PLAN_ACTIVITY_STRONG_NUDGE_TOOL_CALLS - PLAN_ACTIVITY_NUDGE_TOOL_CALLS))
                .map(|_| tool_call(cersei_tools::tool_names::READ, false)),
        );

        let action =
            PlanModeContract::new().after_tool_use_action(&agent, &tool_calls, &mut progress);
        assert_eq!(
            action,
            Some(PlanModeStopAction::Continue(PlanModeNudge::ActivityStrong))
        );
    }

    #[test]
    fn plan_contract_breaks_after_successful_submit_plan() {
        let agent = plan_agent();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let action = PlanModeContract::new().stop_action(&agent, &tool_calls);

        assert_eq!(action, Some(PlanModeStopAction::Break));
    }

    #[test]
    fn plan_contract_breaks_after_successful_submit_plan_tool_use() {
        let agent = plan_agent();
        let mut progress = PlanModeProgress::default();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];

        let action =
            PlanModeContract::new().after_tool_use_action(&agent, &tool_calls, &mut progress);

        assert_eq!(action, Some(PlanModeStopAction::Break));
    }
}
