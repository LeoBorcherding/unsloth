use async_trait::async_trait;
use cersei_types::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt::Write as _;

use crate::context::ToolContext;
use crate::result::ToolResult;
use crate::tool_presentation::{ToolDisplayKind, ToolPresentation};

// ─── Model-facing tool contracts ────────────────────────────────────────────

/// Model-facing contract for one exposed tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolContract {
    pub name: String,
    pub summary: String,
    pub usage: String,
    pub schema: Value,
    pub permission_level: PermissionLevel,
    pub mode_scope: ToolUseScope,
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
        let mut text = String::new();
        self.write_description_examples_and_recovery(&mut text);
        text.trim().to_string()
    }

    fn write_description_examples_and_recovery(&self, text: &mut String) {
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
        permission_level: tool.permission_level(),
        mode_scope: tool.use_scope(),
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

    /// Human-readable description shown to the model.
    fn description(&self) -> &str;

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
        ToolContract {
            name: self.name().to_string(),
            summary: self
                .description()
                .lines()
                .next()
                .unwrap_or_default()
                .to_string(),
            usage: self.description().to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: self.use_scope(),
            examples: Vec::new(),
            recovery: String::new(),
        }
    }

    /// Convert to a `ToolDefinition` for the provider.
    fn to_definition(&self) -> ToolDefinition {
        self.contract().to_definition()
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
    Dangerous,
    Forbidden,
}

// ─── Tool use scopes ────────────────────────────────────────────────────────

/// Declares which session modes may expose a tool to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolUseScope {
    /// Visible in default toolsets.
    AllModes,
    /// Visible only in the default built-in toolset.
    DefaultModeOnly,
    /// The tool is only visible while plan mode is active.
    PlanOnly,
}

impl ToolUseScope {
    /// Returns whether this scope can be exposed during normal build turns.
    #[must_use]
    pub const fn visible_in_build_mode(self) -> bool {
        !matches!(self, Self::PlanOnly)
    }

    /// Returns whether this scope can be exposed during plan turns.
    #[must_use]
    pub const fn visible_in_plan_mode(self) -> bool {
        matches!(self, Self::AllModes | Self::PlanOnly)
    }

    /// Returns whether this scope belongs in the default Mimir toolset.
    #[must_use]
    pub const fn visible_in_default_mode(self) -> bool {
        matches!(self, Self::AllModes | Self::DefaultModeOnly)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        anchor_edit::EditFileTool, code_search::CodeSearchTool, file_create::CreateFileTool,
        file_read::ReadFileTool, glob_tool::GlobTool, grep_tool::GrepTool,
        intermediate_answer::IntermediateAnswerTool, shell::ShellTool, submit::SubmitTool,
        web_fetch::WebFetchTool, web_search::WebSearchTool,
    };

    #[test]
    fn explicit_contract_closes_representative_builtin_schemas() {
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
    fn rendered_contract_labels_usage_examples_and_recovery() {
        let description = ReadFileTool.contract().to_definition().description;
        assert!(description.starts_with("Description:\nRead one or more regular text files."));
        assert!(description.contains("\n\nUsage:\n"));
        assert!(description.contains("\n\nExamples:\n"));
        assert!(description.contains("\n\nRecovery:\n"));
    }

    #[test]
    fn selected_tool_contracts_avoid_broad_tool_suppression_phrases() {
        let contracts = [
            ReadFileTool.contract(),
            ShellTool.contract(),
            GrepTool.contract(),
            GlobTool.contract(),
            CodeSearchTool::new().contract(),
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
        let code_search = CodeSearchTool::new().contract();
        let grep = GrepTool.contract();
        let read = ReadFileTool.contract();
        let edit = EditFileTool.contract();
        let shell = ShellTool.contract();
        let submit = SubmitTool.contract();
        let side_answer = IntermediateAnswerTool.contract();

        assert!(
            code_search
                .usage
                .contains("inspect exact files with read_file")
        );
        assert!(code_search.recovery.contains("search_contents_by_grep"));
        assert!(code_search.recovery.contains("search_paths_by_glob"));
        assert!(
            grep.recovery
                .contains("include_anchors=true before editing")
        );
        assert!(read.recovery.contains("current full-line anchors"));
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
                .usage
                .contains("without replacing the saved plan")
        );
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
