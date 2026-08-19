use async_trait::async_trait;
use cersei_types::ToolDefinition;
use serde_json::{Map, Value};
use std::fmt::Write as _;

use crate::context::ToolContext;
use crate::result::ToolResult;
use crate::tool_presentation::{ToolDisplayKind, ToolPresentation};

// ─── Model-facing tool contracts ────────────────────────────────────────────

/// Model-facing contract for one exposed tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolContract {
    pub name: String,
    pub summary: String,
    pub usage: String,
    pub schema: Value,
    pub examples: Vec<String>,
    pub recovery: String,
}

impl ToolContract {
    /// Converts this contract to the provider request shape.
    #[must_use]
    pub fn to_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: self.render_provider_description(),
            input_schema: self.schema.clone(),
        }
    }

    fn render_provider_description(&self) -> String {
        if !self.is_detailed() {
            return self.summary.trim().to_string();
        }

        let mut text = String::new();
        self.write_detailed_description(&mut text);
        text.trim().to_string()
    }

    fn is_detailed(&self) -> bool {
        !self.usage.trim().is_empty()
            || !self.examples.is_empty()
            || !self.recovery.trim().is_empty()
    }

    fn write_detailed_description(&self, text: &mut String) {
        text.push_str("\nDescription:\n");
        text.push_str(self.summary.trim());
        if self.usage.trim() != self.summary.trim() && !self.usage.trim().is_empty() {
            text.push_str("\n\nUsage:\n");
            text.push_str(self.usage.trim());
        }
        if !self.examples.is_empty() {
            text.push_str("\n\nExamples:\n");
            for example in &self.examples {
                let _ = writeln!(text, "- `{example}`");
            }
        }
        if !self.recovery.trim().is_empty() {
            let _ = write!(text, "\n\nRecovery:\n{}", self.recovery.trim());
        }
    }
}

/// Builds a compact model-facing contract for `tool`.
///
/// Compact contracts render only their concise description and normalized JSON Schema.
#[must_use]
pub fn compact_contract<T: Tool + ?Sized>(tool: &T, summary: impl Into<String>) -> ToolContract {
    ToolContract {
        name: tool.name().to_string(),
        summary: summary.into(),
        usage: String::new(),
        schema: normalize_builtin_input_schema(tool.input_schema()),
        examples: Vec::new(),
        recovery: String::new(),
    }
}

/// Builds a complete model-facing contract for `tool`.
///
/// This constructor keeps provider descriptions consistent across built-in and
/// product-owned tools while closing every object in the supplied JSON Schema.
///
/// # Examples
/// ```
/// use cersei_tools::{explicit_contract, file_read::ReadFileTool};
///
/// let contract = explicit_contract(
///     &ReadFileTool,
///     "Read text files.",
///     "Use bounded line ranges for large files.",
///     &[r#"{"paths":["src/lib.rs"]}"#],
///     "Retry with an exact path when a file is missing.",
/// );
/// assert_eq!(contract.name, "read_file");
/// ```
#[must_use]
pub fn explicit_contract<T: Tool + ?Sized>(
    tool: &T,
    summary: impl Into<String>,
    usage: impl Into<String>,
    examples: &[&str],
    recovery: impl Into<String>,
) -> ToolContract {
    ToolContract {
        name: tool.name().to_string(),
        summary: summary.into(),
        usage: usage.into(),
        schema: normalize_builtin_input_schema(tool.input_schema()),
        examples: examples
            .iter()
            .map(|example| (*example).to_string())
            .collect(),
        recovery: recovery.into(),
    }
}

fn normalize_builtin_input_schema(mut schema: Value) -> Value {
    close_schema_objects(&mut schema);
    schema
}

fn close_schema_objects(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if schema_describes_object(map) && !map.contains_key("additionalProperties") {
                map.insert("additionalProperties".to_string(), Value::Bool(false));
            }
            for value in map.values_mut() {
                close_schema_objects(value);
            }
        }
        Value::Array(values) => {
            for value in values {
                close_schema_objects(value);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn schema_describes_object(map: &Map<String, Value>) -> bool {
    map.contains_key("properties") || schema_type_includes_object(map.get("type"))
}

fn schema_type_includes_object(schema_type: Option<&Value>) -> bool {
    match schema_type {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds
            .iter()
            .any(|kind| kind.as_str().is_some_and(|kind| kind == "object")),
        Some(Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_)) | None => false,
    }
}

// ─── Tool trait ──────────────────────────────────────────────────────────────

#[async_trait]
pub trait Tool: Send + Sync {
    /// Tool name (used by the model to invoke it).
    fn name(&self) -> &str;

    /// Mimir-facing display category for transcript rendering.
    fn display_kind(&self) -> ToolDisplayKind;

    /// Mimir-facing presentation metadata for transcript rendering.
    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind())
    }

    /// JSON Schema for the tool's input parameters.
    fn input_schema(&self) -> Value;

    /// Permission level required for this tool.
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    /// Returns which session modes may expose this tool to the model.
    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    /// Returns whether this tool can be used in the current environment.
    fn is_available(&self) -> bool {
        true
    }

    /// Execute the tool with the given JSON input.
    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult;

    /// Convert to a structured model-facing tool contract.
    fn contract(&self) -> ToolContract {
        compact_contract(self, self.name().replace('_', " "))
    }
}

// ─── Permission levels ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    None,
    ReadOnly,
    Write,
    Execute,
}

// ─── Tool use scopes ────────────────────────────────────────────────────────

/// Declares which execution contexts may expose a tool to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolUseScope {
    /// Visible in build and plan modes.
    AllModes,
    /// The tool is only visible while plan mode is active.
    PlanOnly,
    /// The tool is only visible while a build-mode goal is active.
    GoalOnly,
}

impl ToolUseScope {
    /// Returns whether this scope can be exposed during normal build turns.
    #[must_use]
    pub const fn visible_in_build_mode(self) -> bool {
        matches!(self, Self::AllModes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        anchor_edit::EditFileTool, file_create::CreateFileTool, file_read::ReadFileTool,
        glob_tool::GlobTool, grep_tool::GrepTool, intermediate_answer::IntermediateAnswerTool,
        shell::ShellTool, submit::SubmitTool, web_fetch::WebFetchTool, web_search::WebSearchTool,
    };

    #[test]
    fn compact_and_explicit_contracts_close_representative_builtin_schemas() {
        let contracts = [
            ReadFileTool.contract(),
            ShellTool.contract(),
            GrepTool.contract(),
            GlobTool.contract(),
            SubmitTool.contract(),
        ];

        for contract in contracts {
            assert_closed_object_schemas(&contract.name, &contract.schema, "$");
        }
    }

    #[test]
    fn compact_and_detailed_contracts_render_distinctly() {
        let compact = ReadFileTool.contract().to_definition().description;
        assert!(compact.starts_with("Read regular text files;"));
        for label in ["Description:", "Usage:", "Examples:", "Recovery:"] {
            assert!(!compact.contains(label));
        }

        let detailed = ShellTool.contract().to_definition().description;
        assert!(detailed.starts_with("Description:\nExecute standard non-interactive"));
        for label in ["Description:", "Usage:", "Examples:", "Recovery:"] {
            assert!(detailed.contains(label));
        }
    }
    #[test]
    fn selected_tool_contracts_match_reviewed_structured_snapshots() {
        let compact_cases = [
            (
                "read_file",
                ReadFileTool.contract(),
                "Read regular text files; directory paths are invalid. Reads over 50 KiB require bounded line ranges; use include_anchors=true to obtain exact edit_file anchors. Unchanged full-file rereads may return a hash notice, reset by compaction.",
            ),
            (
                "search_contents_by_grep",
                GrepTool.contract(),
                "Search file contents with a regex and return sorted matches. Scope large searches, paginate broad results, and request anchors when results will feed edit_file.",
            ),
            (
                "search_paths_by_glob",
                GlobTool.contract(),
                "Find sorted file paths by glob pattern. Scope large searches and paginate broad result sets.",
            ),
            (
                "create",
                CreateFileTool.contract(),
                "Create a new regular file and missing parent directories from complete content. Existing paths require edit_file, and anchor prefixes in content are stripped.",
            ),
            (
                "fetch_url",
                WebFetchTool.contract(),
                "Fetch readable text from a specific URL. Bound large pages with max_chars and never put credentials in URLs.",
            ),
            (
                "web_search",
                WebSearchTool::new().contract(),
                "Search current public web information. Use recent mode only for fresh updates; availability requires a configured provider API key.",
            ),
        ];

        for (label, contract, expected_summary) in compact_cases {
            assert_eq!(contract.summary, expected_summary, "{label}: summary");
            assert_eq!(contract.usage, "", "{label}: usage");
            assert!(contract.examples.is_empty(), "{label}: examples");
            assert_eq!(contract.recovery, "", "{label}: recovery");
            assert_eq!(
                contract.to_definition().description,
                expected_summary,
                "{label}: complete provider-visible description"
            );
        }

        let detailed_cases = [
            (
                "shell",
                ShellTool.contract(),
                "Execute standard non-interactive terminal commands and manage retained sessions.",
                expected_shell_usage(),
                vec![
                    r#"{"command":"pwd"}"#,
                    r#"{"command":"cargo test --workspace","timeout_seconds":600,"yield_time_ms":30000}"#,
                    r#"{"action":"inspect","session_id":1234,"yield_time_ms":10000}"#,
                    r#"{"action":"terminate","session_id":1234}"#,
                ],
                "Keep the returned session_id. Inspect without a cursor to atomically drain only unread output. Inspection waits for its effective 5-300 second window while collecting output and returns early when the process exits; responses report requested and effective waits. Terminate sessions that are no longer needed. Session teardown cleans up retained process trees and logs.",
            ),
            (
                "edit_file",
                EditFileTool.contract(),
                "Edit files using anchored line references.",
                "Capability: applies broad or multi-hunk edits to existing files using Anchor§line references copied exactly from visible anchored output, such as read_file(include_anchors=true) or updated context returned by edit_file. Anchor words are opaque session-scoped tokens; never invent them from symbols, filenames, or line text. Later reads do not invalidate earlier anchors, and unchanged lines retain their anchors across edits. edit_file reconciles current file content before applying, so each anchor word must still exist and its supplied line content must match the current file. For replace ranges, put the first line in anchor and the last line in end_anchor; never paste the whole range into either field. replace overwrites the inclusive anchor..end_anchor range; insert_before and insert_after insert raw text around anchor and ignore end_anchor. The text field is raw final file content and must not contain anchor prefixes. Batch related independent edits in one files array when ranges do not overlap; if two planned edits touch the same range, merge them into one replace range or use smaller calls when the edit is uncertain.".to_string(),
                vec![
                    r#"{"files":[{"path":"src/lib.rs","edits":[{"edit_type":"replace","anchor":"Beacon§let old = true;","end_anchor":"Beacon§let old = true;","text":"let old = false;"}]}]}"#,
                    r#"{"files":[{"path":"src/lib.rs","edits":[{"edit_type":"replace","anchor":"Beacon§fn old() {","end_anchor":"Harbor§}","text":"fn new() {\n}"}]}]}"#,
                    r#"{"files":[{"path":"src/lib.rs","edits":[{"edit_type":"replace","anchor":"Beacon§let old = true;","end_anchor":"Beacon§let old = true;","text":"let old = false;"},{"edit_type":"insert_after","anchor":"Harbor§let done = true;","text":"\nlet audited = true;"}]},{"path":"src/main.rs","edits":[{"edit_type":"insert_before","anchor":"Cedar§fn main() {","text":"use crate::run;\n"}]}]}"#,
                ],
                "If edit_file reports that an anchor no longer exists or its line content changed, rerun read_file for that affected range with include_anchors=true and retry with current full-line anchors. A later read of another range does not make an earlier anchor stale. Never derive an anchor word from code text. Use smaller edit_file calls when an edit is uncertain, or merge overlapping edits into one replace range.",
            ),
        ];

        for (label, contract, summary, usage, examples, recovery) in detailed_cases {
            assert_eq!(contract.summary, summary, "{label}: summary");
            assert_eq!(contract.usage, usage, "{label}: usage");
            assert_eq!(contract.examples, examples, "{label}: examples");
            assert_eq!(contract.recovery, recovery, "{label}: recovery");
            assert_eq!(
                contract.to_definition().description,
                detailed_provider_description(summary, &usage, &examples, recovery),
                "{label}: complete provider-visible description"
            );
        }
    }

    fn detailed_provider_description(
        summary: &str,
        usage: &str,
        examples: &[&str],
        recovery: &str,
    ) -> String {
        let examples = examples
            .iter()
            .map(|example| format!("- `{example}`"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "Description:\n{summary}\n\nUsage:\n{usage}\n\nExamples:\n{examples}\n\n\nRecovery:\n{recovery}"
        )
    }

    #[test]
    fn core_contracts_preserve_labelled_cross_tool_reinforcement_fields() {
        enum Field {
            Summary,
            Usage,
            Recovery,
        }
        let cases = [
            (
                "grep_requests_anchors",
                GrepTool.contract(),
                Field::Summary,
                "Search file contents with a regex and return sorted matches. Scope large searches, paginate broad results, and request anchors when results will feed edit_file.",
            ),
            (
                "read_provides_edit_anchors",
                ReadFileTool.contract(),
                Field::Summary,
                "Read regular text files; directory paths are invalid. Reads over 50 KiB require bounded line ranges; use include_anchors=true to obtain exact edit_file anchors. Unchanged full-file rereads may return a hash notice, reset by compaction.",
            ),
            (
                "edit_requires_visible_anchors",
                EditFileTool.contract(),
                Field::Usage,
                "Capability: applies broad or multi-hunk edits to existing files using Anchor§line references copied exactly from visible anchored output, such as read_file(include_anchors=true) or updated context returned by edit_file. Anchor words are opaque session-scoped tokens; never invent them from symbols, filenames, or line text. Later reads do not invalidate earlier anchors, and unchanged lines retain their anchors across edits. edit_file reconciles current file content before applying, so each anchor word must still exist and its supplied line content must match the current file. For replace ranges, put the first line in anchor and the last line in end_anchor; never paste the whole range into either field. replace overwrites the inclusive anchor..end_anchor range; insert_before and insert_after insert raw text around anchor and ignore end_anchor. The text field is raw final file content and must not contain anchor prefixes. Batch related independent edits in one files array when ranges do not overlap; if two planned edits touch the same range, merge them into one replace range or use smaller calls when the edit is uncertain.",
            ),
            (
                "edit_recovers_with_current_anchors",
                EditFileTool.contract(),
                Field::Recovery,
                "If edit_file reports that an anchor no longer exists or its line content changed, rerun read_file for that affected range with include_anchors=true and retry with current full-line anchors. A later read of another range does not make an earlier anchor stale. Never derive an anchor word from code text. Use smaller edit_file calls when an edit is uncertain, or merge overlapping edits into one replace range.",
            ),
            (
                "shell_uses_authoritative_terminal_status",
                ShellTool.contract(),
                Field::Usage,
                Box::leak(expected_shell_usage().into_boxed_str()),
            ),
            (
                "submit_follows_read_only_investigation",
                SubmitTool.contract(),
                Field::Usage,
                "Capability: finalizes one complete Plan Mode implementation plan after read-only investigation. Input contains proposal tabs and delivery stages, preferably in a separate delivery_plan; the optional name is normalized to kebab-case. For codebase tasks, include concrete files/symbols and a validation strategy. Stages should be real implementation milestones, not micro-tasks or a final generic testing chore; generic low-evidence plans are not ready. If investigation proved requested functionality already exists, the plan must cover only the remaining delta and must not add already-existing code.",
            ),
            (
                "side_answer_defers_plan_changes_to_submit",
                IntermediateAnswerTool.contract(),
                Field::Summary,
                "Answer a Plan Mode side question without replacing the saved plan. Use submit instead when the plan must change.",
            ),
        ];

        for (label, contract, field, expected) in cases {
            let actual = match field {
                Field::Summary => contract.summary.as_str(),
                Field::Usage => contract.usage.as_str(),
                Field::Recovery => contract.recovery.as_str(),
            };
            assert_eq!(actual, expected, "{label}");
        }
    }

    fn expected_shell_usage() -> String {
        let mut usage = "Capability: runs commands through retained sessions. The shell remains brave-by-default, with no built-in command allowlist or mandatory confirmation round. Every launch receives a non-interactive environment and disconnected stdin; commands that may prompt must still use non-interactive flags. A run that finishes within its effective 250-30000 ms yield window returns its final result; otherwise it returns a short numeric session_id. Inspect atomically drains only unread output and waits for its effective 5000-300000 ms window while collecting new output, returning early only when the process exits or the call is cancelled. Responses report requested and effective waits, and always distinguish wait expiry from terminal process state. Treat every response's terminal status as authoritative. The model never manages byte cursors. Terminate stops the retained process tree. Total timeout_seconds remains independent of yield windows.".to_string();
        if cfg!(windows) {
            usage.push_str(" On Windows, prefer PowerShell cmdlets with -LiteralPath for user paths and verify absolute targets before recursive delete or move operations.");
        }
        usage
    }

    fn assert_closed_object_schemas(tool_name: &str, schema: &Value, path: &str) {
        match schema {
            Value::Object(map) => {
                if schema_describes_object(map) {
                    assert_eq!(
                        map.get("additionalProperties").and_then(Value::as_bool),
                        Some(false),
                        "{tool_name} has open object schema at {path}"
                    );
                }
                for (key, value) in map {
                    assert_closed_object_schemas(tool_name, value, &format!("{path}.{key}"));
                }
            }
            Value::Array(values) => {
                for (index, value) in values.iter().enumerate() {
                    assert_closed_object_schemas(tool_name, value, &format!("{path}[{index}]"));
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
        }
    }
}
