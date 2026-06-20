use std::collections::HashMap;

use tokio::sync::mpsc;

use crate::{
    Agent, ToolCallRecord,
    benchmark::{BenchmarkVerification, check_tests, is_verification_tool_call},
    events::{PlanModeNudgeEvent, PlanModeNudgeKind, SessionEvent},
    plan_mode::{MAX_PLAN_SUBMIT_NUDGES, PlanModeContract, PlanModeStopAction},
};

use super::guidance::GuidanceQueue;

const MAX_TOKENS_RETRY_LIMIT: u32 = 3;
const BENCHMARK_MAX_RETRIES: u32 = 4;
const DOOM_LOOP_WINDOW: usize = 6;
const DOOM_LOOP_IDENTICAL_FAILURES: usize = 3;
// Mimir-style soft checkpoint cadence: multiple graph-backed model steps without
// a plan submission are a trajectory signal, not a cap.
const GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD: u32 = 3;
const GRAPH_DISCOVERY_TOOL_NUDGE_THRESHOLD: usize = 8;
const GRAPH_POST_CHECKPOINT_NUDGE_GAP: u32 = 2;
// Late enough to allow broad plans, early enough to prevent graph-mode turns
// from accumulating provider input after the useful evidence is already present.
const GRAPH_SUBMIT_PLAN_TOOL_NUDGE_THRESHOLD: usize = 24;
// The repetition window catches local loops without scanning the entire run history.
const GRAPH_REPEAT_WINDOW: usize = 8;
const GRAPH_REPEATED_INVOCATION_THRESHOLD: usize = 3;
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
    graph_tool_calls_seen: usize,
    graph_tool_batches: u32,
    graph_checkpoint_nudged: bool,
    graph_repetition_nudged: bool,
    graph_submit_plan_nudged: bool,
    graph_submit_plan_nudge_graph_calls: usize,
    last_graph_nudge_status: Option<&'static str>,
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
            None => {
                self.handle_graph_investigation_nudge(
                    graph_plan_mode_active(agent),
                    tool_calls,
                    guidance,
                );
                StopDecision::Continue
            }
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

    pub(super) fn take_graph_nudge_status(&mut self) -> Option<&'static str> {
        self.last_graph_nudge_status.take()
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
            "Plan Mode stopped without submit_plan after {} submit-plan nudges",
            self.plan_submit_nudges
        )
    }

    fn handle_graph_investigation_nudge(
        &mut self,
        graph_plan_mode_active: bool,
        tool_calls: &[ToolCallRecord],
        guidance: &mut GuidanceQueue,
    ) {
        if !graph_plan_mode_active {
            return;
        }

        let graph_calls = graph_discovery_tool_count(tool_calls);

        if self.should_nudge_graph_submit_plan_after_status(tool_calls) {
            self.enqueue_graph_submit_plan_nudge(graph_calls, guidance);
            return;
        }

        if self.should_repeat_graph_submit_plan_nudge(graph_calls) {
            self.enqueue_graph_submit_plan_nudge(graph_calls, guidance);
            return;
        }

        if graph_calls == 0 || graph_calls == self.graph_tool_calls_seen {
            return;
        }

        self.graph_tool_batches = self.graph_tool_batches.saturating_add(1);
        self.graph_tool_calls_seen = graph_calls;

        if self.should_nudge_graph_submit_plan(graph_calls, tool_calls) {
            self.enqueue_graph_submit_plan_nudge(graph_calls, guidance);
            return;
        }

        if !self.graph_repetition_nudged && repeated_graph_investigation(tool_calls) {
            self.graph_repetition_nudged = true;
            guidance.push_graph_repeated_investigation();
            self.last_graph_nudge_status = Some("Graph Mode: nudging repeated investigation");
            return;
        }

        if !self.graph_checkpoint_nudged
            && (self.graph_tool_batches >= GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD
                || graph_calls >= GRAPH_DISCOVERY_TOOL_NUDGE_THRESHOLD)
        {
            self.graph_checkpoint_nudged = true;
            guidance.push_graph_checkpoint();
            self.last_graph_nudge_status = Some("Graph Mode: checkpointing investigation");
            return;
        }

        if self.graph_checkpoint_nudged
            && !self.graph_repetition_nudged
            && self.graph_tool_batches
                >= GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD + GRAPH_POST_CHECKPOINT_NUDGE_GAP
        {
            self.graph_repetition_nudged = true;
            guidance.push_graph_repeated_investigation();
            self.last_graph_nudge_status = Some("Graph Mode: nudging continued investigation");
        }
    }

    fn should_nudge_graph_submit_plan(
        &self,
        graph_calls: usize,
        tool_calls: &[ToolCallRecord],
    ) -> bool {
        if self.graph_submit_plan_nudged {
            return false;
        }

        if graph_calls >= GRAPH_DISCOVERY_TOOL_NUDGE_THRESHOLD
            && latest_graph_evidence_enough_for_plan(tool_calls)
        {
            return true;
        }

        if !self.graph_checkpoint_nudged || !self.graph_repetition_nudged {
            return false;
        }

        graph_calls >= GRAPH_SUBMIT_PLAN_TOOL_NUDGE_THRESHOLD
            || graph_investigation_after_submit_ready_status(tool_calls)
    }

    fn should_nudge_graph_submit_plan_after_status(&self, tool_calls: &[ToolCallRecord]) -> bool {
        !self.graph_submit_plan_nudged && latest_status_requests_plan_submission(tool_calls)
    }

    fn should_repeat_graph_submit_plan_nudge(&self, graph_calls: usize) -> bool {
        self.graph_submit_plan_nudged && graph_calls > self.graph_submit_plan_nudge_graph_calls
    }

    fn enqueue_graph_submit_plan_nudge(
        &mut self,
        graph_calls: usize,
        guidance: &mut GuidanceQueue,
    ) {
        self.graph_submit_plan_nudged = true;
        self.graph_submit_plan_nudge_graph_calls = graph_calls;
        self.graph_tool_calls_seen = graph_calls;
        guidance.push_graph_submit_plan_now();
        self.last_graph_nudge_status = Some("Graph Mode: nudging plan submission");
    }
}

fn graph_plan_mode_active(agent: &Agent) -> bool {
    let session_id = agent
        .conversation
        .session_id
        .as_deref()
        .expect("agent session id is assigned during build");
    agent.mode() == crate::SessionMode::Plan && agent.runtime.tool_runtime.is_graph_mode(session_id)
}

fn graph_discovery_tool_count(tool_calls: &[ToolCallRecord]) -> usize {
    tool_calls
        .iter()
        .filter(|tool_call| is_graph_discovery_tool(&tool_call.name))
        .count()
}

fn repeated_graph_investigation(tool_calls: &[ToolCallRecord]) -> bool {
    repeated_recent_key(tool_calls, graph_invocation_key)
        || repeated_recent_key(tool_calls, graph_scope_key)
}

fn repeated_recent_key(
    tool_calls: &[ToolCallRecord],
    key_for: fn(&ToolCallRecord) -> Option<String>,
) -> bool {
    let mut counts = HashMap::<String, usize>::new();
    for key in tool_calls
        .iter()
        .rev()
        .filter_map(key_for)
        .take(GRAPH_REPEAT_WINDOW)
    {
        let count = counts.entry(key).or_default();
        *count = count.saturating_add(1);
        if *count >= GRAPH_REPEATED_INVOCATION_THRESHOLD {
            return true;
        }
    }
    false
}

fn graph_invocation_key(tool_call: &ToolCallRecord) -> Option<String> {
    if !is_graph_discovery_tool(&tool_call.name) {
        return None;
    }
    let mut key = String::with_capacity(tool_call.name.len() + 64);
    key.push_str(&tool_call.name);
    key.push('\n');
    append_canonical_json(&tool_call.input, &mut key);
    Some(key)
}

fn graph_scope_key(tool_call: &ToolCallRecord) -> Option<String> {
    let input = &tool_call.input;
    match tool_call.name.as_str() {
        cersei_tools::tool_names::GRAPH_OPEN_SYMBOL => {
            input_string(input, "qualified_name").map(|handle| format!("open_symbol:{handle}"))
        }
        cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT => {
            input_string(input, "query").map(|query| format!("find_code_context:{query}"))
        }
        cersei_tools::tool_names::GRAPH_INSPECT_CODE_CONTEXT => input
            .get("targets")
            .map(serde_json::Value::to_string)
            .map(|targets| format!("inspect_code_context:{targets}")),
        cersei_tools::tool_names::GRAPH_SEARCH_TEXT => input_string(input, "path")
            .or_else(|| input_string(input, "path_filter"))
            .or_else(|| input_string(input, "file_pattern"))
            .map(|scope| format!("search_text:{scope}")),
        cersei_tools::tool_names::GRAPH_FIND_CALLERS => {
            input_string(input, "function_name").map(|name| format!("find_callers:{name}"))
        }
        cersei_tools::tool_names::GRAPH_TRACE_SYMBOL => {
            input_string(input, "function_name").map(|name| format!("trace_symbol:{name}"))
        }
        cersei_tools::tool_names::GRAPH_FIND_CODE => {
            graph_find_code_subject(input).map(|subject| format!("find_code:{subject}"))
        }
        _ => None,
    }
}

fn graph_find_code_subject(input: &serde_json::Value) -> Option<String> {
    input_string(input, "query")
        .or_else(|| input_string(input, "name_pattern"))
        .or_else(|| input_string(input, "qn_pattern"))
        .or_else(|| {
            input
                .get("semantic_query")
                .map(serde_json::Value::to_string)
        })
}

fn input_string(input: &serde_json::Value, key: &str) -> Option<String> {
    input
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn is_graph_discovery_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT
            | cersei_tools::tool_names::GRAPH_INSPECT_CODE_CONTEXT
            | cersei_tools::tool_names::GRAPH_FIND_CODE
            | cersei_tools::tool_names::GRAPH_FIND_CALLERS
            | cersei_tools::tool_names::GRAPH_SEARCH_TEXT
            | cersei_tools::tool_names::GRAPH_TRACE_SYMBOL
            | cersei_tools::tool_names::GRAPH_OPEN_SYMBOL
    )
}

fn graph_investigation_after_submit_ready_status(tool_calls: &[ToolCallRecord]) -> bool {
    let mut saw_graph_after_status = false;
    for tool_call in tool_calls.iter().rev() {
        if tool_call.name == cersei_tools::tool_names::SUBMIT_PLAN {
            return false;
        }
        if is_graph_discovery_tool(&tool_call.name) {
            saw_graph_after_status = true;
            continue;
        }
        if tool_call.name == cersei_tools::tool_names::UPDATE_STATUS {
            return saw_graph_after_status && update_status_says_submit_plan(&tool_call.input);
        }
    }
    false
}

fn latest_graph_evidence_enough_for_plan(tool_calls: &[ToolCallRecord]) -> bool {
    for tool_call in tool_calls.iter().rev() {
        match tool_call.name.as_str() {
            cersei_tools::tool_names::SUBMIT_PLAN => return false,
            name if is_graph_discovery_tool(name) && !tool_call.is_error => {
                if tool_result_says_enough_for_plan(&tool_call.result) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn tool_result_says_enough_for_plan(result: &str) -> bool {
    result
        .lines()
        .any(|line| line.trim().eq_ignore_ascii_case("enough_for_plan: true"))
        || result.contains("\"enough_for_plan\":true")
        || result.contains("\"enough_for_plan\": true")
}

fn latest_status_requests_plan_submission(tool_calls: &[ToolCallRecord]) -> bool {
    for tool_call in tool_calls.iter().rev() {
        match tool_call.name.as_str() {
            cersei_tools::tool_names::SUBMIT_PLAN => return false,
            cersei_tools::tool_names::UPDATE_STATUS => {
                return update_status_says_submit_plan(&tool_call.input);
            }
            _ => {}
        }
    }
    false
}

fn update_status_says_submit_plan(input: &serde_json::Value) -> bool {
    input
        .get("next_step")
        .and_then(serde_json::Value::as_str)
        .is_some_and(text_says_submit_plan)
        || input
            .get("items")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.get("status").and_then(serde_json::Value::as_str) == Some("in_progress")
                        && item
                            .get("step")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(text_says_submit_plan)
                })
            })
}

fn text_says_submit_plan(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("submit") && lower.contains("plan")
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

async fn send_plan_nudge(agent: &Agent, event_tx: &mpsc::Sender<SessionEvent>, count: u32) {
    let event = SessionEvent::Plan(crate::events::PlanEvent::ModeNudged(PlanModeNudgeEvent {
        kind: PlanModeNudgeKind::SubmitPlan,
        count,
        max: MAX_PLAN_SUBMIT_NUDGES,
    }));
    send_event(agent, event_tx, event).await;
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
    fn graph_investigation_checkpoint_nudges_after_batch_cadence() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for batch in 0..GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD {
            let calls = (0..=batch)
                .map(|index| {
                    tool_call(
                        cersei_tools::tool_names::GRAPH_FIND_CODE,
                        serde_json::json!({ "query": format!("symbol {index}") }),
                        false,
                    )
                })
                .collect::<Vec<_>>();

            policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);
        }

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphInvestigationCheckpoint))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: checkpointing investigation")
        );
    }

    #[test]
    fn graph_investigation_checkpoint_uses_agent_plan_and_graph_modes() {
        let session_id = "graph-plan-session";
        let agent = Agent::builder()
            .provider(NoopProvider)
            .working_dir(std::env::temp_dir())
            .session_id(session_id)
            .auto_compact(false)
            .build_sync()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        agent.runtime.tool_runtime.set_graph_mode(session_id, true);
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for batch in 0..GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD {
            let calls = (0..=batch)
                .map(|index| {
                    tool_call(
                        cersei_tools::tool_names::GRAPH_FIND_CODE,
                        serde_json::json!({ "query": format!("symbol {index}") }),
                        false,
                    )
                })
                .collect::<Vec<_>>();

            assert_eq!(
                policy.handle_after_tool_use(&agent, &calls, &mut guidance),
                StopDecision::Continue
            );
        }

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphInvestigationCheckpoint))
        );
    }

    #[test]
    fn graph_investigation_ignores_default_mode() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for batch in 0..GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD {
            let calls = (0..=batch)
                .map(|index| {
                    tool_call(
                        cersei_tools::tool_names::GRAPH_FIND_CODE,
                        serde_json::json!({ "query": format!("symbol {index}") }),
                        false,
                    )
                })
                .collect::<Vec<_>>();

            policy.handle_graph_investigation_nudge(false, &calls, &mut guidance);
        }

        assert!(guidance.drain_nudges().is_empty());
    }

    #[test]
    fn graph_repeated_investigation_nudges_before_checkpoint() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let calls = (0..GRAPH_REPEATED_INVOCATION_THRESHOLD)
            .map(|_| {
                tool_call(
                    cersei_tools::tool_names::GRAPH_OPEN_SYMBOL,
                    serde_json::json!({ "qualified_name": "project.module.Symbol" }),
                    false,
                )
            })
            .collect::<Vec<_>>();

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphRepeatedInvestigation))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging repeated investigation")
        );
        assert!(
            !nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphInvestigationCheckpoint))
        );
    }

    #[test]
    fn graph_continued_investigation_nudges_after_checkpoint() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for batch in 0..GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD {
            let calls = (0..=batch)
                .map(|index| {
                    tool_call(
                        cersei_tools::tool_names::GRAPH_FIND_CODE,
                        serde_json::json!({ "query": format!("symbol {index}") }),
                        false,
                    )
                })
                .collect::<Vec<_>>();

            policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);
        }

        assert!(
            guidance
                .drain_nudges()
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphInvestigationCheckpoint))
        );

        for batch in GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD
            ..GRAPH_DISCOVERY_BATCH_NUDGE_THRESHOLD + GRAPH_POST_CHECKPOINT_NUDGE_GAP
        {
            let calls = (0..=batch)
                .map(|index| {
                    tool_call(
                        cersei_tools::tool_names::GRAPH_FIND_CODE,
                        serde_json::json!({ "query": format!("symbol {index}") }),
                        false,
                    )
                })
                .collect::<Vec<_>>();

            policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);
        }

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphRepeatedInvestigation))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging continued investigation")
        );
    }

    #[test]
    fn graph_submit_plan_nudges_after_late_tool_threshold() {
        let mut policy = StopPolicy::new();
        policy.graph_checkpoint_nudged = true;
        policy.graph_repetition_nudged = true;
        let mut guidance = GuidanceQueue::new();
        let calls = (0..GRAPH_SUBMIT_PLAN_TOOL_NUDGE_THRESHOLD)
            .map(|index| {
                tool_call(
                    cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT,
                    serde_json::json!({ "query": format!("symbol {index}") }),
                    false,
                )
            })
            .collect::<Vec<_>>();

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging plan submission")
        );
    }

    #[test]
    fn graph_submit_plan_waits_for_evidence_threshold() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let calls = (0..GRAPH_DISCOVERY_TOOL_NUDGE_THRESHOLD - 1)
            .map(|index| {
                tool_call_with_result(
                    cersei_tools::tool_names::GRAPH_INSPECT_CODE_CONTEXT,
                    serde_json::json!({ "targets": [format!("project.Symbol{index}")] }),
                    "coverage:\nenough_for_plan: true\nmissing_facts: []",
                    false,
                )
            })
            .collect::<Vec<_>>();

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        assert!(
            !guidance
                .drain_nudges()
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );
    }

    #[test]
    fn graph_submit_plan_nudges_after_enough_evidence_threshold() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let calls = (0..GRAPH_DISCOVERY_TOOL_NUDGE_THRESHOLD)
            .map(|index| {
                tool_call_with_result(
                    cersei_tools::tool_names::GRAPH_INSPECT_CODE_CONTEXT,
                    serde_json::json!({ "targets": [format!("project.Symbol{index}")] }),
                    "coverage:\nenough_for_plan: true\nmissing_facts: []",
                    false,
                )
            })
            .collect::<Vec<_>>();

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        assert!(
            guidance
                .drain_nudges()
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging plan submission")
        );
    }

    #[test]
    fn graph_submit_plan_nudges_after_submit_ready_status() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let calls = vec![tool_call(
            cersei_tools::tool_names::UPDATE_STATUS,
            serde_json::json!({
                "items": [
                    { "status": "in_progress", "step": "Submit plan" }
                ],
                "next_step": "Submit the plan with all integration points covered."
            }),
            false,
        )];

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        let nudges = guidance.drain_nudges();
        assert!(
            nudges
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging plan submission")
        );
    }

    #[test]
    fn graph_submit_plan_nudge_does_not_fire_after_submission() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();
        let calls = vec![
            tool_call(
                cersei_tools::tool_names::UPDATE_STATUS,
                serde_json::json!({ "next_step": "Submit the plan." }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::SUBMIT_PLAN,
                serde_json::json!({ "plan": "Change the code and test it." }),
                false,
            ),
        ];

        policy.handle_graph_investigation_nudge(true, &calls, &mut guidance);

        assert!(guidance.drain_nudges().is_empty());
        assert_eq!(policy.take_graph_nudge_status(), None);
    }

    #[test]
    fn graph_submit_plan_nudge_repeats_after_ignored_graph_call() {
        let mut policy = StopPolicy::new();
        policy.graph_checkpoint_nudged = true;
        policy.graph_repetition_nudged = true;
        let mut guidance = GuidanceQueue::new();
        let initial_calls = (0..GRAPH_SUBMIT_PLAN_TOOL_NUDGE_THRESHOLD)
            .map(|index| {
                tool_call(
                    cersei_tools::tool_names::GRAPH_FIND_CODE_CONTEXT,
                    serde_json::json!({ "query": format!("symbol {index}") }),
                    false,
                )
            })
            .collect::<Vec<_>>();

        policy.handle_graph_investigation_nudge(true, &initial_calls, &mut guidance);
        assert!(
            guidance
                .drain_nudges()
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );

        let mut ignored_calls = initial_calls;
        ignored_calls.push(tool_call(
            cersei_tools::tool_names::GRAPH_INSPECT_CODE_CONTEXT,
            serde_json::json!({ "targets": ["project.module.Symbol"] }),
            false,
        ));

        policy.handle_graph_investigation_nudge(true, &ignored_calls, &mut guidance);

        assert!(
            guidance
                .drain_nudges()
                .iter()
                .any(|nudge| matches!(nudge, ContractNudge::GraphSubmitPlanNow))
        );
        assert_eq!(
            policy.take_graph_nudge_status(),
            Some("Graph Mode: nudging plan submission")
        );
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
