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

/// Declares which session modes may expose a tool to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolUseScope {
    /// Visible in build and plan modes.
    AllModes,
    /// The tool is only visible while plan mode is active.
    PlanOnly,
}

impl ToolUseScope {
    /// Returns whether this scope can be exposed during normal build turns.
    #[must_use]
    pub const fn visible_in_build_mode(self) -> bool {
        !matches!(self, Self::PlanOnly)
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
    fn selected_tool_contracts_avoid_broad_tool_suppression_phrases() {
        let contracts = [
            ReadFileTool.contract(),
            ShellTool.contract(),
            GrepTool.contract(),
            GlobTool.contract(),
            EditFileTool.contract(),
            CreateFileTool.contract(),
            WebFetchTool.contract(),
            WebSearchTool::new().contract(),
        ];
        let prohibited = [
            "only if necessary",
            "use sparingly",
            "use tools less",
            "avoid using tools",
        ];
        for contract in contracts {
            let description = contract.to_definition().description.to_lowercase();
            for phrase in prohibited {
                assert!(
                    !description.contains(phrase),
                    "{} contract contains broad suppression phrase `{phrase}`",
                    contract.name
                );
            }
        }
    }
    #[test]
    fn core_contracts_keep_selective_cross_tool_reinforcement() {
        let grep = GrepTool.contract();
        let read = ReadFileTool.contract();
        let edit = EditFileTool.contract();
        let shell = ShellTool.contract();
        let submit = SubmitTool.contract();
        let side_answer = IntermediateAnswerTool.contract();

        assert!(grep.summary.contains("request anchors"));
        assert!(read.summary.contains("exact edit_file anchors"));
        assert!(
            edit.usage
                .contains("copied exactly from visible anchored output")
        );
        assert!(edit.recovery.contains("current full-line anchors"));
        assert!(shell.usage.contains("brave-by-default"));
        assert!(shell.usage.contains("terminal status as authoritative"));
        assert!(submit.usage.contains("after read-only investigation"));
        assert!(
            side_answer
                .summary
                .contains("without replacing the saved plan")
        );
        assert!(side_answer.summary.contains("Use submit instead"));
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
