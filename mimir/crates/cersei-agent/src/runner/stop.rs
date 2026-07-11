use crate::{Agent, ToolCallRecord};

use super::guidance::GuidanceQueue;

const MAX_TOKENS_RETRY_LIMIT: u32 = 3;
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
    doom_loop_warned: bool,
}

impl StopPolicy {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn reset_max_tokens(&mut self) {
        self.max_tokens_retries = 0;
    }

    pub(super) const fn handle_end_turn() -> StopDecision {
        StopDecision::Break
    }

    pub(super) const fn handle_terminal_stop() -> StopDecision {
        StopDecision::Break
    }

    pub(super) fn handle_after_tool_use(
        agent: &Agent,
        tool_calls: &[ToolCallRecord],
        plan_terminal_tool_seen: bool,
    ) -> StopDecision {
        if agent.mode() != crate::SessionMode::Plan {
            return StopDecision::Continue;
        }
        if plan_terminal_tool_seen {
            return StopDecision::Break;
        }
        if tool_calls.is_empty() {
            return StopDecision::Continue;
        }
        StopDecision::Continue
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::RequestGuidance;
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

            model_result: result.to_string(),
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
        let request_guidance = guidance.drain();

        assert!(
            request_guidance
                .iter()
                .any(|item| matches!(item, RequestGuidance::MaxTokenContinuation))
        );
    }

    #[test]
    fn doom_loop_ignores_successful_repeated_tool_patterns() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["src/provider.rs"] }),
                false,
            ),
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["src/provider.rs"] }),
                false,
            ),
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["src/provider.rs"] }),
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
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                true,
            ),
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider enum", "path": "src" }),
                true,
            ),
            tool_call(
                "search_contents_by_grep",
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
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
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
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                "shell",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                "shell",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                "shell",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_canonicalizes_failed_argument_order() {
        let mut policy = StopPolicy::new();
        let first = serde_json::json!({ "paths": ["missing.rs"], "end_line": 20 });
        let mut second = serde_json::Map::new();
        second.insert("end_line".to_string(), serde_json::json!(20));
        second.insert("paths".to_string(), serde_json::json!(["missing.rs"]));
        let calls = vec![
            tool_call(cersei_tools::tool_names::READ_FILE, first.clone(), true),
            tool_call(
                cersei_tools::tool_names::READ_FILE,
                serde_json::Value::Object(second),
                true,
            ),
            tool_call(cersei_tools::tool_names::READ_FILE, first, true),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }
}
