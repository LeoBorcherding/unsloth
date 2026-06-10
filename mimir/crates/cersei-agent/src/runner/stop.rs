use tokio::sync::mpsc;

use crate::{Agent, ToolCallRecord, events::AgentEvent};

use super::guidance::GuidanceQueue;

const MAX_TOKENS_RETRY_LIMIT: u32 = 3;
const BENCHMARK_MAX_RETRIES: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopDecision {
    Continue,
    Break,
}

#[derive(Debug, Default)]
pub(super) struct StopPolicy {
    max_tokens_retries: u32,
    depth_nudge_sent: bool,
    plan_submit_nudge_sent: bool,
    plan_todo_nudge_sent: bool,
    plan_exploration_nudge_sent: bool,
    benchmark_retries: u32,
    doom_loop_warned: bool,
    completion_verified: bool,
}

pub(super) struct EndTurnContext<'a> {
    pub(super) agent: &'a Agent,
    pub(super) prompt: &'a str,
    pub(super) tool_calls: &'a [ToolCallRecord],
    pub(super) had_tool_use: bool,
    pub(super) turn: u32,
    pub(super) event_tx: &'a mpsc::Sender<AgentEvent>,
    pub(super) guidance: &'a mut GuidanceQueue,
}

impl StopPolicy {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn reset_max_tokens(&mut self) {
        self.max_tokens_retries = 0;
    }

    pub(super) async fn handle_end_turn(&mut self, context: EndTurnContext<'_>) -> StopDecision {
        if self.should_verify_completion(context.agent, context.tool_calls, context.turn) {
            self.completion_verified = true;
            context.guidance.push_completion_verify();
            send_status(
                context.agent,
                context.event_tx,
                "Nudging agent to verify before completion",
            )
            .await;
            return StopDecision::Continue;
        }

        if let Some(decision) = self
            .handle_plan_mode(
                context.agent,
                context.prompt,
                context.tool_calls,
                context.event_tx,
                context.guidance,
            )
            .await
        {
            return decision;
        }

        if let Some(decision) = self
            .handle_benchmark(
                context.agent,
                context.prompt,
                context.tool_calls,
                context.event_tx,
                context.guidance,
            )
            .await
        {
            return decision;
        }

        if context.agent.mode() != crate::SessionMode::Plan
            && context.had_tool_use
            && context.turn <= 4
            && !self.depth_nudge_sent
        {
            self.depth_nudge_sent = true;
            context.guidance.push_depth();
            return StopDecision::Continue;
        }

        StopDecision::Break
    }

    pub(super) fn handle_max_tokens(&mut self, guidance: &mut GuidanceQueue) -> StopDecision {
        self.max_tokens_retries = self.max_tokens_retries.saturating_add(1);
        if self.max_tokens_retries > MAX_TOKENS_RETRY_LIMIT {
            return StopDecision::Break;
        }

        guidance.push_max_tokens_continuation();
        StopDecision::Continue
    }

    pub(super) fn detect_doom_loop(&mut self, tool_calls: &[ToolCallRecord]) -> bool {
        if self.doom_loop_warned || tool_calls.len() < 6 {
            return false;
        }

        let names: Vec<&str> = tool_calls
            .iter()
            .rev()
            .take(6)
            .map(|tool_call| tool_call.name.as_str())
            .collect();
        let errors: Vec<bool> = tool_calls
            .iter()
            .rev()
            .take(6)
            .map(|tool_call| tool_call.is_error)
            .collect();

        let is_three_identical = names.len() >= 3
            && names[0] == names[1]
            && names[1] == names[2]
            && errors[0]
            && errors[1]
            && errors[2];
        let is_two_call_pattern = names.len() >= 6
            && names[0] == names[2]
            && names[2] == names[4]
            && names[1] == names[3]
            && names[3] == names[5];

        if is_three_identical || is_two_call_pattern {
            self.doom_loop_warned = true;
            return true;
        }

        false
    }

    fn should_verify_completion(
        &self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        turn: u32,
    ) -> bool {
        agent.runtime.benchmark_mode
            && !self.completion_verified
            && turn >= 3
            && !tool_calls
                .iter()
                .rev()
                .take(5)
                .any(is_verification_tool_call)
    }

    async fn handle_plan_mode(
        &mut self,
        agent: &Agent,
        prompt: &str,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<AgentEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        if agent.mode() != crate::SessionMode::Plan {
            return None;
        }
        if !agent_has_submit_plan(agent) {
            return None;
        }

        if has_successful_submit_plan(tool_calls) {
            return Some(StopDecision::Break);
        }

        if has_incomplete_plan_todos(agent) && !self.plan_todo_nudge_sent {
            self.plan_todo_nudge_sent = true;
            guidance.push_plan_todo();
            send_status(
                agent,
                event_tx,
                "Plan Mode: continuing incomplete planning tasks",
            )
            .await;
            return Some(StopDecision::Continue);
        }

        if is_non_trivial_repo_task(agent, prompt)
            && !has_meaningful_plan_exploration(tool_calls)
            && !self.plan_exploration_nudge_sent
        {
            self.plan_exploration_nudge_sent = true;
            guidance.push_plan_exploration();
            send_status(agent, event_tx, "Plan Mode: nudging targeted investigation").await;
            return Some(StopDecision::Continue);
        }

        if !self.plan_submit_nudge_sent {
            self.plan_submit_nudge_sent = true;
            guidance.push_plan_submit();
            send_status(agent, event_tx, "Plan Mode: nudging SubmitPlan").await;
            return Some(StopDecision::Continue);
        }

        Some(StopDecision::Break)
    }

    async fn handle_benchmark(
        &mut self,
        agent: &Agent,
        prompt: &str,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<AgentEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        if !agent.runtime.benchmark_mode
            || self.benchmark_retries >= BENCHMARK_MAX_RETRIES
            || !mentions_verification_command(prompt)
        {
            return None;
        }

        match benchmark_check_tests(tool_calls) {
            BenchmarkVerification::NotRun => {
                if self.benchmark_retries == 0 {
                    self.benchmark_retries = self.benchmark_retries.saturating_add(1);
                    guidance.push_benchmark_test();
                    send_status(
                        agent,
                        event_tx,
                        "Benchmark: nudge to run instruction's test command",
                    )
                    .await;
                    Some(StopDecision::Continue)
                } else {
                    Some(StopDecision::Break)
                }
            }
            BenchmarkVerification::Failed(test_output) => {
                self.benchmark_retries = self.benchmark_retries.saturating_add(1);
                let truncated: String = test_output.chars().take(3000).collect();
                guidance.push_benchmark_failed(
                    self.benchmark_retries,
                    BENCHMARK_MAX_RETRIES,
                    &truncated,
                );
                send_status(
                    agent,
                    event_tx,
                    &format!(
                        "Benchmark: retry {}/{}",
                        self.benchmark_retries, BENCHMARK_MAX_RETRIES
                    ),
                )
                .await;
                Some(StopDecision::Continue)
            }
            BenchmarkVerification::Passed => Some(StopDecision::Break),
        }
    }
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

fn has_incomplete_plan_todos(agent: &Agent) -> bool {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    agent
        .runtime
        .tool_runtime
        .get_todos(session_id)
        .iter()
        .any(|todo| todo.status != cersei_tools::todo_write::TodoStatus::Completed)
}

fn has_meaningful_plan_exploration(tool_calls: &[ToolCallRecord]) -> bool {
    tool_calls
        .iter()
        .any(|tool_call| !tool_call.is_error && is_plan_exploration_tool(tool_call.name.as_str()))
}

fn is_plan_exploration_tool(name: &str) -> bool {
    matches!(
        name,
        cersei_tools::tool_names::READ
            | cersei_tools::tool_names::GREP
            | cersei_tools::tool_names::GLOB
            | cersei_tools::tool_names::CODE_SEARCH
            | cersei_tools::tool_names::LSP
            | cersei_tools::tool_names::TOOL_SEARCH
            | cersei_tools::tool_names::SKILL
            | cersei_tools::tool_names::WEB_FETCH
            | cersei_tools::tool_names::WEB_SEARCH
            | cersei_tools::tool_names::EXA_SEARCH
    )
}

fn is_non_trivial_repo_task(agent: &Agent, prompt: &str) -> bool {
    let cwd = &agent.runtime.working_dir;
    let repo_like = cwd.join(".git").exists()
        || cwd.join("Cargo.toml").exists()
        || cwd.join("package.json").exists()
        || cwd.join("pyproject.toml").exists()
        || cwd.join("go.mod").exists();
    if !repo_like {
        return false;
    }

    let prompt = prompt.to_ascii_lowercase();
    [
        "add",
        "build",
        "change",
        "fix",
        "implement",
        "integrate",
        "migrate",
        "refactor",
        "update",
    ]
    .iter()
    .any(|keyword| prompt.contains(keyword))
}

#[derive(Debug)]
enum BenchmarkVerification {
    NotRun,
    Failed(String),
    Passed,
}

fn benchmark_check_tests(tool_calls: &[ToolCallRecord]) -> BenchmarkVerification {
    let test_patterns = [
        "run-tests",
        "run_tests",
        "pytest",
        "python -m pytest",
        "bash run-tests.sh",
        "npm test",
        "cargo test",
        "go test",
        "make test",
        "jest",
        "mocha",
        "unittest",
    ];

    let mut found_test_run = false;
    let mut last_test_failed = false;
    let mut last_test_output = String::new();

    for tool_call in tool_calls.iter().rev().take(30) {
        if tool_call.name != "Bash" && tool_call.name != "bash" {
            continue;
        }

        let command = tool_call
            .input
            .get("command")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");

        if !test_patterns
            .iter()
            .any(|pattern| command.contains(pattern))
        {
            continue;
        }

        found_test_run = true;
        last_test_output.clone_from(&tool_call.result);
        if tool_call.is_error {
            last_test_failed = true;
            break;
        }

        let result_lower = tool_call.result.to_lowercase();
        let has_pass = result_lower.contains("passed")
            || result_lower.contains("success")
            || result_lower.contains("all tests")
            || result_lower.contains("exit code 0")
            || tool_call.result.contains("PASSED")
            || tool_call.result.contains("PASS")
            || (result_lower.contains(" ok") && !result_lower.contains("not ok"));

        let has_failure = result_lower.contains("failed")
            || result_lower.contains("failure")
            || result_lower.contains("traceback")
            || result_lower.contains("not ok")
            || result_lower.contains("assertion")
            || (result_lower.contains("error")
                && !result_lower.contains("error handling")
                && !result_lower.contains("error_"));

        last_test_failed = has_failure && !has_pass;
        break;
    }

    if !found_test_run {
        BenchmarkVerification::NotRun
    } else if last_test_failed {
        BenchmarkVerification::Failed(last_test_output)
    } else {
        BenchmarkVerification::Passed
    }
}

fn is_verification_tool_call(tool_call: &ToolCallRecord) -> bool {
    let command = tool_call
        .input
        .get("command")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    command.contains("cat ")
        || command.contains("python ")
        || command.contains("test")
        || command.contains("verify")
        || command.contains("node ")
        || command.contains("./")
        || command.contains("check")
}

fn mentions_verification_command(prompt: &str) -> bool {
    prompt.contains("test_outputs.py")
        || prompt.contains("run_tests")
        || prompt.contains("run-tests")
        || prompt.contains("pytest")
        || prompt.contains("verify.py")
        || prompt.contains("check.py")
        || prompt.contains("npm test")
        || prompt.contains("cargo test")
        || prompt.contains("make test")
}

async fn send_status(agent: &Agent, event_tx: &mpsc::Sender<AgentEvent>, status: &str) {
    let event = AgentEvent::Status(status.to_string());
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use std::time::Duration;

    struct NoopProvider;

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

    fn bash_call(command: &str, result: &str, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: "Bash".to_string(),
            id: "tool-1".to_string(),
            input: serde_json::json!({ "command": command }),
            result: result.to_string(),
            is_error,
            duration: Duration::ZERO,
        }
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

    fn plan_agent() -> Agent {
        let agent = Agent::builder()
            .provider(NoopProvider)
            .tool(cersei_tools::submit_plan::SubmitPlanTool)
            .session_id("plan-session")
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent
    }

    #[test]
    fn benchmark_check_uses_latest_test_result() {
        let calls = vec![
            bash_call("cargo test", "failed", true),
            bash_call("cargo test", "test result: ok. 1 passed", false),
        ];

        assert!(matches!(
            benchmark_check_tests(&calls),
            BenchmarkVerification::Passed
        ));
    }

    #[test]
    fn max_tokens_enqueue_request_local_continuation() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        assert_eq!(
            policy.handle_max_tokens(&mut guidance),
            StopDecision::Continue
        );
        let system = guidance
            .drain_into_system(None)
            .expect("continuation should be sent as system guidance");

        assert!(system.contains("Continue from exactly where you stopped."));
    }

    #[tokio::test]
    async fn plan_mode_nudges_submit_plan_once_after_exploration() {
        let agent = plan_agent();
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::READ, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = policy
            .handle_end_turn(EndTurnContext {
                agent: &agent,
                prompt: "implement structured plans",
                tool_calls: &tool_calls,
                had_tool_use: true,
                turn: 1,
                event_tx: &event_tx,
                guidance: &mut guidance,
            })
            .await;

        assert_eq!(decision, StopDecision::Continue);
        let system = guidance
            .drain_into_system(None)
            .expect("submit nudge should be queued");
        assert!(system.contains("SubmitPlan"));

        let decision = policy
            .handle_end_turn(EndTurnContext {
                agent: &agent,
                prompt: "implement structured plans",
                tool_calls: &tool_calls,
                had_tool_use: true,
                turn: 2,
                event_tx: &event_tx,
                guidance: &mut guidance,
            })
            .await;

        assert_eq!(decision, StopDecision::Break);
        assert_eq!(guidance.drain_into_system(None), None);
    }

    #[tokio::test]
    async fn plan_mode_breaks_after_successful_submit_plan() {
        let agent = plan_agent();
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let tool_calls = vec![tool_call(cersei_tools::tool_names::SUBMIT_PLAN, false)];
        let (event_tx, _event_rx) = mpsc::channel(8);

        let decision = policy
            .handle_end_turn(EndTurnContext {
                agent: &agent,
                prompt: "implement structured plans",
                tool_calls: &tool_calls,
                had_tool_use: true,
                turn: 1,
                event_tx: &event_tx,
                guidance: &mut guidance,
            })
            .await;

        assert_eq!(decision, StopDecision::Break);
        assert_eq!(guidance.drain_into_system(None), None);
    }
}
