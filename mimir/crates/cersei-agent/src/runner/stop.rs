use tokio::sync::mpsc;

use cersei_tools::{
    tool_names,
    tool_primitives::bash_safety::{BashCommandInvocation, analyze_command},
};

use crate::{
    Agent, ToolCallRecord,
    events::{PlanModeNudgeEvent, PlanModeNudgeKind, SessionEvent},
    plan_mode::{MAX_PLAN_SUBMIT_NUDGES, PlanModeContract, PlanModeStopAction},
};

use super::guidance::GuidanceQueue;

const MAX_TOKENS_RETRY_LIMIT: u32 = 3;
const BENCHMARK_MAX_RETRIES: u32 = 4;
const DOOM_LOOP_WINDOW: usize = 6;
const DOOM_LOOP_IDENTICAL_FAILURES: usize = 3;
// Tool inputs can contain long commands or generated JSON. Keep signatures bounded so
// loop detection remains cheap while still distinguishing meaningful argument changes.
const MAX_SIGNATURE_STRING_CHARS: usize = 256;
const MAX_SIGNATURE_ARRAY_ITEMS: usize = 16;
const MAX_SIGNATURE_OBJECT_FIELDS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopDecision {
    Continue,
    Break,
}

#[derive(Debug, Default)]
pub(super) struct StopPolicy {
    max_tokens_retries: u32,
    plan_submit_nudges: u32,
    benchmark_retries: u32,
    doom_loop_warned: bool,
    completion_verified: bool,
}

pub(super) struct EndTurnContext<'a> {
    pub(super) agent: &'a Agent,
    pub(super) prompt: &'a str,
    pub(super) tool_calls: &'a [ToolCallRecord],
    pub(super) turn: u32,
    pub(super) event_tx: &'a mpsc::Sender<SessionEvent>,
    pub(super) guidance: &'a mut GuidanceQueue,
}

pub(super) struct TerminalStopContext<'a> {
    pub(super) agent: &'a Agent,
    pub(super) tool_calls: &'a [ToolCallRecord],
    pub(super) event_tx: &'a mpsc::Sender<SessionEvent>,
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
            .handle_plan_stop(
                context.agent,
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

        StopDecision::Break
    }

    pub(super) async fn handle_terminal_stop(
        &mut self,
        context: TerminalStopContext<'_>,
    ) -> StopDecision {
        self.handle_plan_stop(
            context.agent,
            context.tool_calls,
            context.event_tx,
            context.guidance,
        )
        .await
        .unwrap_or(StopDecision::Break)
    }

    #[expect(
        clippy::unused_self,
        reason = "stop-policy methods keep a uniform mutable receiver API"
    )]
    pub(super) fn handle_after_tool_use(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        guidance: &mut GuidanceQueue,
    ) -> StopDecision {
        match PlanModeContract::after_tool_use_action(agent, tool_calls) {
            Some(PlanModeStopAction::Break) => StopDecision::Break,
            Some(PlanModeStopAction::Continue(nudge)) => {
                guidance.push_plan_nudge(nudge);
                StopDecision::Continue
            }
            None => StopDecision::Continue,
        }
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
        if self.doom_loop_warned || tool_calls.len() < DOOM_LOOP_IDENTICAL_FAILURES {
            return false;
        }

        let recent: Vec<Option<String>> = tool_calls
            .iter()
            .rev()
            .take(DOOM_LOOP_WINDOW)
            .map(failed_invocation_key)
            .collect();

        let is_three_identical = recent.len() >= DOOM_LOOP_IDENTICAL_FAILURES
            && same_failed_key(&recent, 0, 1)
            && same_failed_key(&recent, 1, 2);
        let is_two_call_pattern = recent.len() >= DOOM_LOOP_WINDOW
            && recent.iter().take(DOOM_LOOP_WINDOW).all(Option::is_some)
            && same_failed_key(&recent, 0, 2)
            && same_failed_key(&recent, 2, 4)
            && same_failed_key(&recent, 1, 3)
            && same_failed_key(&recent, 3, 5);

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

    async fn handle_benchmark(
        &mut self,
        agent: &Agent,
        prompt: &str,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<SessionEvent>,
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

    async fn handle_plan_stop(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<SessionEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        match PlanModeContract::stop_action(agent, tool_calls)? {
            PlanModeStopAction::Break => Some(StopDecision::Break),
            PlanModeStopAction::Continue(nudge) => {
                if self.plan_submit_nudges >= MAX_PLAN_SUBMIT_NUDGES {
                    send_plan_error(agent, event_tx, self.plan_submit_terminal_error()).await;
                    return Some(StopDecision::Break);
                }
                self.plan_submit_nudges = self.plan_submit_nudges.saturating_add(1);
                guidance.push_plan_nudge(nudge);
                send_plan_nudge(agent, event_tx, self.plan_submit_nudges).await;
                send_status(agent, event_tx, nudge.status()).await;
                Some(StopDecision::Continue)
            }
        }
    }

    fn plan_submit_terminal_error(&self) -> String {
        format!(
            "Plan Mode stopped without SubmitPlan after {} submit-plan nudges",
            self.plan_submit_nudges
        )
    }
}

fn failed_invocation_key(tool_call: &ToolCallRecord) -> Option<String> {
    if !tool_call.is_error {
        return None;
    }

    let mut key = String::with_capacity(tool_call.name.len() + 64);
    key.push_str(&tool_call.name);
    key.push('\n');
    append_canonical_json(&tool_call.input, &mut key);
    Some(key)
}

fn same_failed_key(keys: &[Option<String>], left: usize, right: usize) -> bool {
    matches!(
        (keys.get(left), keys.get(right)),
        (Some(Some(left)), Some(Some(right))) if left == right
    )
}

fn append_canonical_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        serde_json::Value::Number(value) => out.push_str(&value.to_string()),
        serde_json::Value::String(value) => append_canonical_string(value, out),
        serde_json::Value::Array(values) => append_canonical_array(values, out),
        serde_json::Value::Object(map) => append_canonical_object(map, out),
    }
}

fn append_canonical_string(value: &str, out: &mut String) {
    out.push('"');
    let mut chars = value.chars();
    for ch in chars.by_ref().take(MAX_SIGNATURE_STRING_CHARS) {
        for escaped in ch.escape_default() {
            out.push(escaped);
        }
    }
    if chars.next().is_some() {
        out.push_str("...");
    }
    out.push('"');
}

fn append_canonical_array(values: &[serde_json::Value], out: &mut String) {
    out.push('[');
    for (index, value) in values.iter().take(MAX_SIGNATURE_ARRAY_ITEMS).enumerate() {
        if index > 0 {
            out.push(',');
        }
        append_canonical_json(value, out);
    }
    if values.len() > MAX_SIGNATURE_ARRAY_ITEMS {
        if !values.is_empty() {
            out.push(',');
        }
        out.push_str("...");
    }
    out.push(']');
}

fn append_canonical_object(map: &serde_json::Map<String, serde_json::Value>, out: &mut String) {
    out.push('{');
    let mut entries = map.iter().collect::<Vec<_>>();
    entries.sort_by_key(|(left, _)| *left);
    for (index, (key, value)) in entries.iter().take(MAX_SIGNATURE_OBJECT_FIELDS).enumerate() {
        if index > 0 {
            out.push(',');
        }
        append_canonical_string(key, out);
        out.push(':');
        append_canonical_json(value, out);
    }
    if entries.len() > MAX_SIGNATURE_OBJECT_FIELDS {
        if !entries.is_empty() {
            out.push(',');
        }
        out.push_str("...");
    }
    out.push('}');
}

#[derive(Debug)]
enum BenchmarkVerification {
    NotRun,
    Failed(String),
    Passed,
}

fn benchmark_check_tests(tool_calls: &[ToolCallRecord]) -> BenchmarkVerification {
    for tool_call in tool_calls.iter().rev().take(30) {
        let Some(run) = BashRun::from_tool_call(tool_call) else {
            continue;
        };

        if !bash_command_runs_tests(run.command) {
            continue;
        }

        return if run.failed {
            BenchmarkVerification::Failed(run.output.to_string())
        } else {
            BenchmarkVerification::Passed
        };
    }

    BenchmarkVerification::NotRun
}

struct BashRun<'a> {
    command: &'a str,
    output: &'a str,
    failed: bool,
}

impl<'a> BashRun<'a> {
    fn from_tool_call(tool_call: &'a ToolCallRecord) -> Option<Self> {
        if tool_call.name != tool_names::BASH {
            return None;
        }

        let command = tool_call
            .details
            .get("command")
            .and_then(serde_json::Value::as_str)?;
        let timed_out = tool_call
            .details
            .get("timedOut")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let exit_code = tool_call
            .details
            .get("exitCode")
            .and_then(serde_json::Value::as_i64);
        let failed = timed_out || tool_call.is_error || exit_code.is_some_and(|code| code != 0);

        Some(Self {
            command,
            output: &tool_call.result,
            failed,
        })
    }
}

fn bash_command_runs_tests(command: &str) -> bool {
    bash_command_has_invocation(command, is_test_invocation)
}

fn bash_command_performs_verification(command: &str) -> bool {
    bash_command_has_invocation(command, is_verification_invocation)
}

fn bash_command_has_invocation(
    command: &str,
    predicate: impl FnMut(&BashCommandInvocation) -> bool,
) -> bool {
    analyze_command(command).invocations.iter().any(predicate)
}

fn is_test_invocation(invocation: &BashCommandInvocation) -> bool {
    let name = command_basename(&invocation.name);
    let args = invocation.args.as_slice();

    match name {
        "pytest" | "jest" | "mocha" | "unittest" => true,
        "cargo" => args
            .first()
            .is_some_and(|arg| matches!(arg.as_str(), "test" | "nextest")),
        "go" => args.first().is_some_and(|arg| arg == "test"),
        "python" | "python3" => python_runs_tests(args),
        "npm" | "pnpm" | "yarn" => package_manager_runs_tests(args),
        "make" => args.iter().any(|arg| is_test_script_name(arg)),
        "bash" | "sh" | "zsh" => shell_runs_test_script(args),
        "uv" => uv_runs_tests(args),
        _ => is_test_script_name(name),
    }
}

fn is_verification_invocation(invocation: &BashCommandInvocation) -> bool {
    if is_test_invocation(invocation) {
        return true;
    }

    let name = command_basename(&invocation.name);
    let args = invocation.args.as_slice();

    match name {
        "cat" | "node" => true,
        "cargo" => args
            .first()
            .is_some_and(|arg| matches!(arg.as_str(), "check" | "clippy" | "fmt")),
        "python" | "python3" => args.iter().any(|arg| is_verification_script_name(arg)),
        "bash" | "sh" | "zsh" => args.iter().any(|arg| is_verification_script_name(arg)),
        "npm" | "pnpm" | "yarn" => package_manager_runs_verification(args),
        _ => is_verification_script_name(name),
    }
}

fn python_runs_tests(args: &[String]) -> bool {
    args.first().is_some_and(|arg| {
        matches!(arg.as_str(), "-m" | "-um")
            && args
                .get(1)
                .is_some_and(|module| matches!(module.as_str(), "pytest" | "unittest"))
    })
}

fn package_manager_runs_tests(args: &[String]) -> bool {
    let Some((command_index, command)) = first_non_option_arg(args) else {
        return false;
    };

    if is_test_script_name(command) {
        return true;
    }

    command == "run"
        && args
            .iter()
            .skip(command_index + 1)
            .find(|arg| !arg.starts_with('-'))
            .is_some_and(|script| is_test_script_name(script))
}

fn package_manager_runs_verification(args: &[String]) -> bool {
    package_manager_runs_tests(args)
        || first_non_option_arg(args)
            .is_some_and(|(_, command)| is_verification_script_name(command))
}

fn shell_runs_test_script(args: &[String]) -> bool {
    first_non_option_arg(args).is_some_and(|(_, script)| is_test_script_name(script))
}

fn uv_runs_tests(args: &[String]) -> bool {
    args.first().is_some_and(|arg| arg == "run")
        && args
            .iter()
            .skip(1)
            .find(|arg| !arg.starts_with('-'))
            .is_some_and(|command| {
                let invocation = BashCommandInvocation {
                    name: command.clone(),
                    args: args.iter().skip(2).cloned().collect(),
                    read_paths: Vec::new(),
                    output_bound: false,
                };
                is_test_invocation(&invocation)
            })
}

fn first_non_option_arg(args: &[String]) -> Option<(usize, &str)> {
    args.iter()
        .enumerate()
        .find(|(_, arg)| !arg.starts_with('-'))
        .map(|(index, arg)| (index, arg.as_str()))
}

fn is_test_script_name(name: &str) -> bool {
    let name = command_basename(name);
    matches!(
        name,
        "test"
            | "test.sh"
            | "test.py"
            | "run-tests"
            | "run-tests.sh"
            | "run_tests"
            | "run_tests.sh"
    ) || name.starts_with("test:")
        || name.starts_with("test-")
        || name.starts_with("test_")
}

fn is_verification_script_name(name: &str) -> bool {
    let name = command_basename(name);
    is_test_script_name(name)
        || matches!(name, "check.py" | "verify.py" | "test_outputs.py")
        || name.starts_with("check:")
        || name.starts_with("check-")
        || name.starts_with("check_")
        || name.starts_with("verify:")
        || name.starts_with("verify-")
        || name.starts_with("verify_")
}

fn command_basename(command: &str) -> &str {
    command.rsplit(['/', '\\']).next().unwrap_or(command)
}

fn is_verification_tool_call(tool_call: &ToolCallRecord) -> bool {
    BashRun::from_tool_call(tool_call)
        .is_some_and(|run| bash_command_performs_verification(run.command))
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

pub(super) async fn send_status(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    status: &str,
) {
    send_event(agent, event_tx, SessionEvent::Status(status.to_string())).await;
}

async fn send_plan_nudge(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, count: u32) {
    let event = SessionEvent::PlanModeNudged(PlanModeNudgeEvent {
        kind: PlanModeNudgeKind::SubmitPlan,
        count,
        max: MAX_PLAN_SUBMIT_NUDGES,
    });
    send_event(agent, event_tx, event).await;
}

async fn send_plan_error(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, message: String) {
    send_event(agent, event_tx, SessionEvent::Error(message)).await;
}

async fn send_event(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, event: SessionEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn tool_call(name: &str, input: serde_json::Value, is_error: bool) -> ToolCallRecord {
        ToolCallRecord {
            name: name.to_string(),
            id: "tool-1".to_string(),
            input,
            result: if is_error { "error" } else { "ok" }.to_string(),
            is_error,
            details: serde_json::Value::Null,
            presentation: cersei_tools::ToolPresentation::new(
                cersei_tools::ToolDisplayKind::for_tool_name(name),
            ),
            duration: Duration::ZERO,
        }
    }

    fn bash_call(command: &str, result: &str, is_error: bool) -> ToolCallRecord {
        let mut call = tool_call(
            cersei_tools::tool_names::BASH,
            serde_json::json!({ "command": command }),
            is_error,
        );
        call.result = result.to_string();
        call.details = serde_json::json!({
            "shell": "bash",
            "command": command,
            "exitCode": i32::from(is_error),
            "timedOut": false,
        });
        call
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
    fn benchmark_check_uses_exit_status_not_output_words() {
        let calls = vec![bash_call(
            "cargo test",
            "failure text in a passing error-handling test",
            false,
        )];

        assert!(matches!(
            benchmark_check_tests(&calls),
            BenchmarkVerification::Passed
        ));
    }

    #[test]
    fn benchmark_check_requires_parsed_test_invocation() {
        let calls = vec![bash_call("echo cargo test failed", "failed", true)];

        assert!(matches!(
            benchmark_check_tests(&calls),
            BenchmarkVerification::NotRun
        ));
    }

    #[test]
    fn benchmark_check_detects_structured_test_invocations() {
        for command in [
            "python -m pytest tests",
            "npm run test:unit",
            "bash run-tests.sh",
        ] {
            let calls = vec![bash_call(command, "ok", false)];

            assert!(matches!(
                benchmark_check_tests(&calls),
                BenchmarkVerification::Passed
            ));
        }
    }

    #[test]
    fn verification_tool_call_uses_parsed_invocation() {
        assert!(is_verification_tool_call(&bash_call(
            "python verify.py",
            "ok",
            false
        )));
        assert!(is_verification_tool_call(&bash_call(
            "cargo check",
            "ok",
            false
        )));
        assert!(!is_verification_tool_call(&bash_call(
            "echo verify.py",
            "ok",
            false
        )));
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

    #[test]
    fn doom_loop_ignores_successful_repeated_tool_patterns() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider" }),
                false,
            ),
            tool_call(
                "open_symbol",
                serde_json::json!({ "handle": "project.Provider" }),
                false,
            ),
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider" }),
                false,
            ),
            tool_call(
                "open_symbol",
                serde_json::json!({ "handle": "project.Provider" }),
                false,
            ),
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider" }),
                false,
            ),
            tool_call(
                "open_symbol",
                serde_json::json!({ "handle": "project.Provider" }),
                false,
            ),
        ];

        assert!(!policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_distinguishes_failed_invocation_arguments() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider" }),
                true,
            ),
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider enum" }),
                true,
            ),
            tool_call(
                "find_code",
                serde_json::json!({ "query": "provider trait" }),
                true,
            ),
        ];

        assert!(!policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_detects_repeated_failed_invocation() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_detects_repeated_failed_two_call_pattern() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Bash",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Bash",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                "Read",
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Bash",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_canonicalizes_failed_argument_order() {
        let mut policy = StopPolicy::new();
        let first = serde_json::json!({ "file_path": "missing.rs", "limit": 20 });
        let mut second = serde_json::Map::new();
        second.insert("limit".to_string(), serde_json::json!(20));
        second.insert("file_path".to_string(), serde_json::json!("missing.rs"));
        let calls = vec![
            tool_call("Read", first.clone(), true),
            tool_call("Read", serde_json::Value::Object(second), true),
            tool_call("Read", first, true),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }
}
