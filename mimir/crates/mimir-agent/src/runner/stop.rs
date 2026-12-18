use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::FinishedTool;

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
    text_tool_call_nudged: bool,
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

    pub(super) fn handle_max_tokens(&mut self, guidance: &mut GuidanceQueue) -> StopDecision {
        self.max_tokens_retries = self.max_tokens_retries.saturating_add(1);
        if self.max_tokens_retries > MAX_TOKENS_RETRY_LIMIT {
            return StopDecision::Break;
        }

        guidance.push_max_tokens_continuation();
        StopDecision::Continue
    }

    /// Whether a final answer that only writes a tool call as text, which a
    /// local server's tool parser missed, gets one corrective nudge instead of
    /// ending the run. Once per run, so a model that keeps doing it still ends.
    pub(super) fn nudge_text_tool_call(&mut self, answer: &str, tool_names: &[String]) -> bool {
        if self.text_tool_call_nudged || !is_text_tool_call(answer, tool_names) {
            return false;
        }
        self.text_tool_call_nudged = true;
        true
    }

    pub(super) fn detect_doom_loop(&mut self, tool_calls: &[FinishedTool]) -> bool {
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

/// An answer that is only a tool-call envelope: `<tool_call>…</tool_call>`,
/// `<function=…>…</function>`, or a JSON object naming a known tool with its
/// arguments, optionally in a code fence.
fn is_text_tool_call(answer: &str, tool_names: &[String]) -> bool {
    let mut text = answer.trim();
    if let Some(fenced) = text.strip_prefix("```")
        && let Some(body) = fenced.strip_suffix("```")
    {
        text = body.split_once('\n').map_or("", |(_, body)| body).trim();
    }
    let tags = text.to_ascii_lowercase();
    if (tags.starts_with("<tool_call>") && tags.ends_with("</tool_call>"))
        || (tags.starts_with("<function=") && tags.ends_with("</function>"))
    {
        return true;
    }
    serde_json::from_str::<serde_json::Value>(text).is_ok_and(|call| {
        call.get("name")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| tool_names.iter().any(|tool| tool == name))
            && (call.get("arguments").is_some() || call.get("parameters").is_some())
    })
}

fn failed_invocation_key(tool_call: &FinishedTool) -> Option<String> {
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
        // Retries often differ only after the cap, such as extra context added
        // to an edit's old_string, so the full text still separates them.
        let digest = Sha256::digest(value.as_bytes());
        let _ = write!(
            out,
            "...{}#{:02x}{:02x}{:02x}{:02x}",
            value.chars().count(),
            digest[0],
            digest[1],
            digest[2],
            digest[3]
        );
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

    #[test]
    fn a_tool_call_written_as_text_is_nudged_once() {
        let tools = vec!["shell".to_string(), "read_file".to_string()];
        for answer in [
            "<tool_call>\n{\"name\": \"shell\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
            "<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>",
            "{\"name\": \"read_file\", \"arguments\": {\"paths\": [\"a.py\"]}}",
            "```json\n{\"name\": \"shell\", \"parameters\": {\"command\": \"ls\"}}\n```",
        ] {
            let mut policy = StopPolicy::new();
            assert!(policy.nudge_text_tool_call(answer, &tools), "{answer}");
            assert!(!policy.nudge_text_tool_call(answer, &tools), "{answer}");
        }
        for answer in [
            "Fixed the bug in `a.py`; the tests pass.",
            "Use `<tool_call>` blocks like this: <tool_call>{}</tool_call> in your config.",
            "{\"name\": \"unknown\", \"arguments\": {}}",
            "{\"name\": \"shell\"}",
        ] {
            assert!(
                !StopPolicy::new().nudge_text_tool_call(answer, &tools),
                "{answer}"
            );
        }
        assert_eq!(RequestGuidance::TextToolCall.trace_name(), "text_tool_call");
    }

    fn tool_call(name: &str, input: serde_json::Value, is_error: bool) -> FinishedTool {
        tool_call_with_result(name, input, if is_error { "error" } else { "ok" }, is_error)
    }

    fn tool_call_with_result(
        name: &str,
        input: serde_json::Value,
        result: &str,
        is_error: bool,
    ) -> FinishedTool {
        FinishedTool {
            invocation_id: "invocation-1".into(),
            display_content: vec![],
            name: name.to_string(),
            id: "tool-1".to_string(),
            input,
            result: result.to_string(),

            model_result: result.to_string(),

            is_error,
            outcome: if is_error {
                mimir_types::ToolOutcome::Failed
            } else {
                mimir_types::ToolOutcome::Completed
            },
            details: serde_json::Value::Null,
            output_profile: mimir_tools::ToolOutputProfile::default(),
            presentation: mimir_tools::ToolPresentation::new(
                mimir_tools::ToolDisplayKind::Generic,
                name,
            ),
            duration: Duration::ZERO,
        }
    }

    #[test]
    fn max_tokens_enqueue_request_local_continuation() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for (call, expected_decision, expected_guidance) in [
            (
                1,
                StopDecision::Continue,
                vec![RequestGuidance::MaxTokenContinuation],
            ),
            (
                2,
                StopDecision::Continue,
                vec![RequestGuidance::MaxTokenContinuation],
            ),
            (
                3,
                StopDecision::Continue,
                vec![RequestGuidance::MaxTokenContinuation],
            ),
            (4, StopDecision::Break, Vec::new()),
        ] {
            assert_eq!(
                policy.handle_max_tokens(&mut guidance),
                expected_decision,
                "decision for max-tokens call {call}"
            );
            assert_eq!(
                guidance.drain(),
                expected_guidance,
                "request-local guidance for max-tokens call {call}"
            );
        }
    }

    #[test]
    fn tool_use_resets_max_tokens_retry_budget() {
        let mut policy = StopPolicy::new();
        let mut guidance = GuidanceQueue::new();

        for call in 1..=MAX_TOKENS_RETRY_LIMIT {
            assert_eq!(
                policy.handle_max_tokens(&mut guidance),
                StopDecision::Continue,
                "pre-reset max-tokens call {call}"
            );
            assert_eq!(
                guidance.drain(),
                vec![RequestGuidance::MaxTokenContinuation]
            );
        }

        // The run loop invokes this reset when the model stop reason is ToolUse.
        policy.reset_max_tokens();

        assert_eq!(
            policy.handle_max_tokens(&mut guidance),
            StopDecision::Continue
        );
        assert_eq!(
            guidance.drain(),
            vec![RequestGuidance::MaxTokenContinuation]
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
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["src/provider.rs"] }),
                false,
            ),
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["src/provider.rs"] }),
                false,
            ),
            tool_call(
                "search_contents_by_grep",
                serde_json::json!({ "pattern": "provider", "path": "src" }),
                false,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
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
    fn doom_loop_distinguishes_arguments_that_differ_past_the_signature_cap() {
        let prefix = "x".repeat(MAX_SIGNATURE_STRING_CHARS);
        let mut policy = StopPolicy::new();
        let calls = ["a", "b", "c"]
            .into_iter()
            .map(|tail| {
                tool_call(
                    "edit_file",
                    serde_json::json!({ "path": "a.py", "old_string": format!("{prefix}{tail}") }),
                    true,
                )
            })
            .collect::<Vec<_>>();
        assert!(!policy.detect_doom_loop(&calls));

        // The same long argument repeated is still one key.
        let repeated = vec![calls[0].clone(), calls[0].clone(), calls[0].clone()];
        assert!(policy.detect_doom_loop(&repeated));
    }

    #[test]
    fn doom_loop_requires_three_identical_failures() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
        ];

        assert!(!policy.detect_doom_loop(&calls));
    }

    #[test]
    fn doom_loop_three_call_pattern_requires_both_key_conjunctions() {
        for recent_paths in [["a", "b", "b"], ["a", "a", "b"]] {
            let calls = recent_paths
                .into_iter()
                .rev()
                .map(|path| {
                    tool_call(
                        mimir_tools::tool_names::READ_FILE,
                        serde_json::json!({ "paths": [path] }),
                        true,
                    )
                })
                .collect::<Vec<_>>();
            let mut policy = StopPolicy::new();

            assert!(
                !policy.detect_doom_loop(&calls),
                "three-call mismatch {recent_paths:?} must not be detected"
            );
        }
    }

    #[test]
    fn doom_loop_detects_repeated_failed_invocation() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
        ];

        assert!(policy.detect_doom_loop(&calls));
        assert!(
            !policy.detect_doom_loop(&calls),
            "doom-loop reporting must be one-shot"
        );
    }

    #[test]
    fn doom_loop_detects_repeated_failed_two_call_pattern() {
        let mut policy = StopPolicy::new();
        let calls = vec![
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                "shell",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::json!({ "paths": ["missing.rs"] }),
                true,
            ),
            tool_call(
                "shell",
                serde_json::json!({ "command": "cat missing.rs" }),
                true,
            ),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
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
    fn doom_loop_mixed_success_and_failure_never_matches_alternating_pattern() {
        for successful_call in 0..DOOM_LOOP_WINDOW {
            let calls = (0..DOOM_LOOP_WINDOW)
                .map(|index| {
                    let path = if index % 2 == 0 {
                        "missing-a.rs"
                    } else {
                        "missing-b.rs"
                    };
                    tool_call(
                        mimir_tools::tool_names::READ_FILE,
                        serde_json::json!({ "paths": [path] }),
                        index != successful_call,
                    )
                })
                .collect::<Vec<_>>();
            let mut policy = StopPolicy::new();

            assert!(
                !policy.detect_doom_loop(&calls),
                "a successful call at conjunction position {successful_call} must break the failed pattern"
            );
        }
    }

    #[test]
    fn doom_loop_alternating_pattern_requires_every_key_conjunction() {
        let mismatches = [
            ["b", "a", "b", "a", "b", "c"],
            ["b", "c", "b", "a", "b", "a"],
            ["b", "a", "b", "a", "c", "a"],
            ["c", "a", "b", "a", "b", "a"],
        ];

        for (conjunction, paths) in mismatches.into_iter().enumerate() {
            let calls = paths
                .into_iter()
                .map(|path| {
                    tool_call(
                        mimir_tools::tool_names::READ_FILE,
                        serde_json::json!({ "paths": [path] }),
                        true,
                    )
                })
                .collect::<Vec<_>>();
            let mut policy = StopPolicy::new();

            assert!(
                !policy.detect_doom_loop(&calls),
                "alternating-pattern conjunction {conjunction} must be required"
            );
        }
    }

    #[test]
    fn doom_loop_canonicalizes_failed_argument_order() {
        let mut policy = StopPolicy::new();
        let first = serde_json::json!({ "paths": ["missing.rs"], "end_line": 20 });
        let mut second = serde_json::Map::new();
        second.insert("end_line".to_string(), serde_json::json!(20));
        second.insert("paths".to_string(), serde_json::json!(["missing.rs"]));
        let calls = vec![
            tool_call(mimir_tools::tool_names::READ_FILE, first.clone(), true),
            tool_call(
                mimir_tools::tool_names::READ_FILE,
                serde_json::Value::Object(second),
                true,
            ),
            tool_call(mimir_tools::tool_names::READ_FILE, first, true),
        ];

        assert!(policy.detect_doom_loop(&calls));
    }
}
