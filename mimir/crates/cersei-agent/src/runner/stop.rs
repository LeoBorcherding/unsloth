use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    benchmark::{BenchmarkVerification, check_tests, is_verification_tool_call},
    events::{PlanModeNudgeEvent, PlanModeNudgeKind, SessionEvent},
    plan_mode::{PlanModeContract, PlanModeNudge, PlanModeStopAction},
    plan_worker::{PlanNudgeOutcome, PlanNudgePolicy},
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
    plan_nudges: PlanNudgePolicy,
    benchmark_retries: u32,
    doom_loop_warned: bool,
    completion_verified: bool,
}

pub(super) struct EndTurnContext<'a> {
    pub(super) agent: &'a Agent,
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

    pub(super) fn handle_after_tool_use(
        &mut self,
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        guidance: &mut GuidanceQueue,
    ) -> StopDecision {
        match PlanModeContract::after_tool_use_action(agent, tool_calls) {
            Some(PlanModeStopAction::Break) => StopDecision::Break,
            Some(PlanModeStopAction::Continue) => {
                if let Some(nudge) = self.plan_nudges.tool_progress_without_submit() {
                    guidance.push_plan_nudge(nudge);
                }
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
        tool_calls: &[ToolCallRecord],
        event_tx: &mpsc::Sender<SessionEvent>,
        guidance: &mut GuidanceQueue,
    ) -> Option<StopDecision> {
        if !agent.runtime.benchmark_mode || self.benchmark_retries >= BENCHMARK_MAX_RETRIES {
            return None;
        }

        match check_tests(tool_calls) {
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
            PlanModeStopAction::Continue => match self.plan_nudges.model_stop_without_submit() {
                PlanNudgeOutcome::Continue { nudge, count, max } => {
                    guidance.push_plan_nudge(nudge);
                    send_plan_nudge(agent, event_tx, nudge, count, max).await;
                    send_status(agent, event_tx, nudge.status()).await;
                    Some(StopDecision::Continue)
                }
                PlanNudgeOutcome::Terminal(message) => {
                    send_plan_error(agent, event_tx, message).await;
                    Some(StopDecision::Break)
                }
            },
        }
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

pub(super) async fn send_status(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    status: &str,
) {
    send_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::Status(status.to_string())),
    )
    .await;
}

async fn send_plan_nudge(
    agent: &Agent,
    event_tx: &mpsc::Sender<SessionEvent>,
    nudge: PlanModeNudge,
    count: u32,
    max: u32,
) {
    let event = SessionEvent::Plan(crate::events::PlanEvent::ModeNudged(PlanModeNudgeEvent {
        kind: nudge_kind(nudge),
        count,
        max,
    }));
    send_event(agent, event_tx, event).await;
}

const fn nudge_kind(nudge: PlanModeNudge) -> PlanModeNudgeKind {
    match nudge {
        PlanModeNudge::Submit => PlanModeNudgeKind::SubmitPlan,
        PlanModeNudge::PartialRefresh => PlanModeNudgeKind::PartialRefresh,
        PlanModeNudge::FullRefresh => PlanModeNudgeKind::FullRefresh,
    }
}

async fn send_plan_error(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, message: String) {
    send_event(
        agent,
        event_tx,
        SessionEvent::Run(crate::events::RunEvent::Error(message)),
    )
    .await;
}

async fn send_event(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, event: SessionEvent) {
    let _ = event_tx.send(event.clone()).await;
    agent.emit(&event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ContractNudge;
    use std::time::Duration;

    fn tool_call(name: &str, input: serde_json::Value, is_error: bool) -> ToolCallRecord {
        tool_call_with_result(name, input, if is_error { "error" } else { "ok" }, is_error)
    }

    fn tool_call_with_result(
        name: &str,
        input: serde_json::Value,
        result: &str,
        is_error: bool,
    ) -> ToolCallRecord {
        ToolCallRecord {
            name: name.to_string(),
            id: "tool-1".to_string(),
            input,
            result: result.to_string(),
            is_error,
            details: serde_json::Value::Null,
            output_profile: cersei_tools::ToolOutputProfile::default(),
            presentation: cersei_tools::ToolPresentation::new(
                cersei_tools::ToolDisplayKind::Generic,
            ),
            duration: Duration::ZERO,
        }
    }

    #[test]
    fn max_tokens_enqueue_request_local_continuation() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        assert_eq!(
            policy.handle_max_tokens(&mut guidance),
            StopDecision::Continue
        );
        let nudges = guidance.drain_nudges();

        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::MaxTokenContinuation))
        );
    }

    #[test]
    fn plan_nudge_event_kinds_serialize_expected_names() {
        assert_eq!(nudge_kind(PlanModeNudge::Submit).as_str(), "submit_plan");
        assert_eq!(
            nudge_kind(PlanModeNudge::PartialRefresh).as_str(),
            "partial_refresh"
        );
        assert_eq!(
            nudge_kind(PlanModeNudge::FullRefresh).as_str(),
            "full_refresh"
        );
    }

    #[test]
    fn doom_loop_ignores_successful_repeated_tool_patterns() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "Grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "src/provider.rs" }),
                false,
            ),
            tool_call(
                "Grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "src/provider.rs" }),
                false,
            ),
            tool_call(
                "Grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "src/provider.rs" }),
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
                "Grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                true,
            ),
            tool_call(
                "Grep",
                serde_json::json!({ "pattern": "provider enum", "path": "src" }),
                true,
            ),
            tool_call(
                "Grep",
                serde_json::json!({ "pattern": "provider trait", "path": "src" }),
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
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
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
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Bash",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::json!({ "file_path": "missing.rs" }),
                true,
            ),
            tool_call(
                "Bash",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::OPEN,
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
            tool_call(cersei_tools::tool_names::OPEN, first.clone(), true),
            tool_call(
                cersei_tools::tool_names::OPEN,
                serde_json::Value::Object(second),
                true,
            ),
            tool_call(cersei_tools::tool_names::OPEN, first, true),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }
}
