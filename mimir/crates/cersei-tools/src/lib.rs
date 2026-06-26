//! cersei-tools: Tool trait, built-in tool implementations, and permission system.
#![warn(clippy::pedantic)]
#![expect(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::format_push_string,
    clippy::manual_let_else,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::non_std_lazy_statics,
    clippy::return_self_not_must_use,
    clippy::single_match_else,
    clippy::uninlined_format_args,
    clippy::unnecessary_literal_bound,
    reason = "cersei-tools has existing internal tool modules not yet pedantic-clean"
)]

pub mod anchor_edit;
pub mod ask_user;
pub mod bash;
pub mod code_search;
pub mod config_tool;
pub mod cron;
pub mod exa_search;
pub mod file_context;
pub mod file_history;
pub mod file_read;
pub mod file_snapshot;
pub mod file_write;
pub mod glob_tool;
pub mod grep_tool;
pub mod intermediate_answer;
pub mod line_anchors;
pub mod lsp_tool;
pub mod notebook_edit;
mod path_guidance;
pub mod permissions;
pub mod powershell;
pub mod remote_trigger;
pub mod replace_symbol;
pub mod send_message;
pub mod skill_tool;
pub mod skills;
pub mod sleep;
pub mod status_update;
pub mod submit_plan;
pub mod synthetic_output;
pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;
pub mod tool_presentation;
pub mod tool_primitives;
pub mod web_fetch;
pub mod web_search;
pub mod worktree;

use async_trait::async_trait;
use cersei_mcp::McpManager;
use cersei_types::{PlanProposal, TOOL_RESULT_MODEL_GUIDANCE_KEY, ToolDefinition};
use permissions::PermissionTarget;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use file_context::{FileContextRecord, FileContextSource};
pub use tool_presentation::{
    ToolDisplayKind, ToolDisplayLabels, ToolPresentation, ToolPreviewPolicy, ToolResultState,
};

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

    /// Renders compact model-facing documentation for this tool.
    #[must_use]
    pub fn render_documentation(&self) -> String {
        self.render_prompt_documentation()
    }

    fn render_prompt_documentation(&self) -> String {
        let mut text = String::new();
        let _ = writeln!(text, "### {}", self.name);
        let _ = writeln!(text, "Signature: `{}`", self.signature());
        text.push_str("Arguments:\n");
        text.push_str(&self.arguments_documentation());
        self.write_description_examples_and_recovery(&mut text);
        text.trim().to_string()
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
            text.push('\n');
            text.push_str(self.usage.trim());
        }
        if !self.examples.is_empty() {
            text.push_str("\n\nExamples:\n");
            for example in &self.examples {
                let _ = writeln!(text, "- `{example}`");
            }
        }
        if !self.recovery.trim().is_empty() {
            let _ = write!(text, "\nRecovery: {}", self.recovery.trim());
        }
    }

    fn signature(&self) -> String {
        let Some(properties) = self.schema.get("properties").and_then(Value::as_object) else {
            return format!("{}()", self.name);
        };
        let required = required_schema_fields(&self.schema);
        let args = properties
            .iter()
            .map(|(name, schema)| {
                let optional_marker = if required.iter().any(|field| field == name) {
                    ""
                } else {
                    "?"
                };
                format!("{name}{optional_marker}: {}", schema_type_name(schema))
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("{}({args})", self.name)
    }

    fn arguments_documentation(&self) -> String {
        let Some(properties) = self.schema.get("properties").and_then(Value::as_object) else {
            return "- none\n".to_string();
        };
        if properties.is_empty() {
            return "- none\n".to_string();
        }

        let required = required_schema_fields(&self.schema);
        let mut text = String::new();
        for (name, schema) in properties {
            let presence = if required.iter().any(|field| field == name) {
                "required"
            } else {
                "optional"
            };
            let description = schema
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("No description provided.");
            let _ = writeln!(
                text,
                "- `{name}` ({}, {presence}): {description}",
                schema_type_name(schema)
            );
        }
        text
    }
}

fn required_schema_fields(schema: &Value) -> Vec<&str> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|fields| fields.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

fn schema_type_name(schema: &Value) -> String {
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let rendered = values
            .iter()
            .filter_map(Value::as_str)
            .map(|value| format!("\"{value}\""))
            .collect::<Vec<_>>();
        if !rendered.is_empty() {
            return rendered.join(" | ");
        }
    }
    match schema.get("type") {
        Some(Value::String(kind)) => kind.clone(),
        Some(Value::Array(kinds)) => kinds
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" | "),
        _ => "value".to_string(),
    }
}

pub(crate) fn explicit_contract<T: Tool + ?Sized>(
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
        schema: tool.input_schema(),
        permission_level: tool.permission_level(),
        mode_scope: tool.use_scope(),
        examples: examples
            .iter()
            .map(|example| (*example).to_string())
            .collect(),
        recovery: recovery.into(),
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
    fn presentation(&self) -> ToolPresentation {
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

    /// Category for grouping in tool listings.
    fn category(&self) -> ToolCategory {
        ToolCategory::Custom
    }

    /// Permission targets affected by this invocation.
    fn permission_targets(&self, _input: &Value, _ctx: &ToolContext) -> Vec<PermissionTarget> {
        vec![
            PermissionTarget::tool(self.name()),
            PermissionTarget::category(self.category()),
        ]
    }

    /// Builds transient preview metadata for a permission prompt.
    fn permission_preview(&self, _input: &Value, _ctx: &ToolContext) -> Option<PermissionPreview> {
        None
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

/// Typed tool execution trait — used with `#[derive(Tool)]`.
#[async_trait]
pub trait ToolExecute: Send + Sync {
    type Input: serde::de::DeserializeOwned + schemars::JsonSchema;

    async fn run(&self, input: Self::Input, ctx: &ToolContext) -> ToolResult;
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

// ─── Tool categories ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    FileSystem,
    Shell,
    Web,
    Memory,
    Orchestration,
    Mcp,
    Custom,
}

// ─── Tool result ─────────────────────────────────────────────────────────────

/// Recoverable anchors preserved when tool output is compacted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalAnchor {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
}

impl RetrievalAnchor {
    /// Returns a compact model-facing anchor line.
    #[must_use]
    pub fn compact_line(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(label) = self.label.as_deref().filter(|label| !label.is_empty()) {
            parts.push(label.to_string());
        }
        if let Some(read_path) = self.read_hint() {
            parts.push(format!("read_file: {read_path}"));
        }

        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// Returns the file-read hint for this anchor.
    #[must_use]
    pub fn read_hint(&self) -> Option<String> {
        let path = self.read_path.as_deref().filter(|path| !path.is_empty())?;
        Some(match (self.start_line, self.end_line) {
            (Some(start), Some(end)) if start != end => format!("{path}:{start}-{end}"),
            (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
            (None, None) => path.to_string(),
        })
    }
}

/// Structured summary of a retrieval result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalProfile {
    pub subject: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shown: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<RetrievalAnchor>,
}

/// Structured summary of file changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileChangeFile>,
}

impl FileChangeProfile {
    /// Creates a profile for one changed file.
    #[must_use]
    pub fn single(file: FileChangeFile) -> Self {
        Self { files: vec![file] }
    }
}

/// Transient metadata shown before a permission decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "preview", rename_all = "snake_case")]
pub enum PermissionPreview {
    /// Preview of proposed file changes.
    FileChange(FileChangeProfile),
}

/// Structured summary of one changed file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeFile {
    pub path: String,
    pub status: FileChangeStatus,
    pub additions: u64,
    pub deletions: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacements: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hunks: Vec<FileChangeHunk>,
}

impl FileChangeFile {
    /// Builds a file-change summary from old and new text.
    #[must_use]
    pub fn from_text_diff(
        path: impl Into<String>,
        status: FileChangeStatus,
        old: &str,
        new: &str,
        replacements: Option<u64>,
        context_lines: usize,
    ) -> Self {
        let hunks = crate::tool_primitives::diff::hunked_line_diff(old, new, context_lines)
            .into_iter()
            .map(|lines| FileChangeHunk {
                lines: lines.into_iter().map(FileChangeLine::from).collect(),
            })
            .collect::<Vec<_>>();
        let additions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Added)
            .count();
        let deletions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Removed)
            .count();

        Self {
            path: path.into(),
            status,
            additions: u64::try_from(additions).unwrap_or(u64::MAX),
            deletions: u64::try_from(deletions).unwrap_or(u64::MAX),
            replacements,
            hunks,
        }
    }
}

/// Final state of a changed file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeStatus {
    Created,
    Updated,
    Deleted,
}

/// Structured hunk in a file change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeHunk {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<FileChangeLine>,
}

/// One line in a file-change hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeLine {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_line: Option<u64>,
    pub kind: FileChangeLineKind,
    pub content: String,
}

impl From<crate::tool_primitives::diff::DiffLine> for FileChangeLine {
    fn from(line: crate::tool_primitives::diff::DiffLine) -> Self {
        let kind = match line.tag {
            crate::tool_primitives::diff::ChangeTag::Added => FileChangeLineKind::Added,
            crate::tool_primitives::diff::ChangeTag::Removed => FileChangeLineKind::Removed,
            crate::tool_primitives::diff::ChangeTag::Unchanged => FileChangeLineKind::Context,
        };

        Self {
            old_line: line.old_line_u64(),
            new_line: line.new_line_u64(),
            kind,
            content: line.content,
        }
    }
}

/// Kind of line in a file-change hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeLineKind {
    Context,
    Added,
    Removed,
}

/// Typed output profile for a tool result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum ToolOutputProfile {
    #[default]
    Generic,
    FileRead(FileReadProfile),
    FileChange(FileChangeProfile),
    Retrieval(RetrievalProfile),
}

/// Structured metadata for one `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadProfile {
    pub files: Vec<FileReadEntry>,
    pub content_fingerprint: String,
}

/// Structured metadata for one file in a `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadEntry {
    pub path: String,
    pub include_anchors: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub total_lines: u64,
    pub lines_returned: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_end_line: Option<u64>,
    pub content_fingerprint: String,
}

impl FileReadProfile {
    /// Returns the first file entry in this read, if any.
    #[must_use]
    pub fn first_file(&self) -> Option<&FileReadEntry> {
        self.files.first()
    }

    /// Returns true when all file entries were full-file reads.
    #[must_use]
    pub fn is_full_file_read(&self) -> bool {
        !self.files.is_empty()
            && self.files.iter().all(|file| {
                file.requested_start_line.is_none() && file.requested_end_line.is_none()
            })
    }

    /// Returns true when at least one file entry used line anchors.
    #[must_use]
    pub fn includes_anchors(&self) -> bool {
        self.files.iter().any(|file| file.include_anchors)
    }
}

impl ToolOutputProfile {
    pub const DETAILS_KEY: &'static str = "output_profile";

    /// Returns true when this profile carries no structured compaction data.
    #[must_use]
    pub const fn is_generic(&self) -> bool {
        matches!(self, Self::Generic)
    }

    /// Reads a profile previously stored in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes this profile into a details object.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(profile) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), profile);
        }
    }

    /// Returns a compact replacement preserving recovery instructions.
    #[must_use]
    pub fn compact_replacement(&self, tool_name: &str, max_anchors: usize) -> Option<String> {
        match self {
            Self::Generic => None,
            Self::FileRead(profile) => Some(compact_file_read(profile)),
            Self::FileChange(profile) => Some(compact_file_change(profile)),
            Self::Retrieval(profile) => Some(compact_retrieval(tool_name, profile, max_anchors)),
        }
    }

    /// Stable label for diagnostics.
    #[must_use]
    pub const fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::FileRead(_) => "file_read",
            Self::FileChange(_) => "file_change",
            Self::Retrieval(_) => "retrieval",
        }
    }
}

fn compact_file_read(profile: &FileReadProfile) -> String {
    let anchors = profile.files.iter().any(|file| file.include_anchors);
    let hints = profile
        .files
        .iter()
        .map(|file| {
            RetrievalAnchor {
                label: None,
                read_path: Some(file.path.clone()),
                start_line: file.start_line,
                end_line: file.end_line,
            }
            .read_hint()
            .unwrap_or_else(|| file.path.clone())
        })
        .collect::<Vec<_>>()
        .join(", ");
    let anchor = if hints.is_empty() {
        "unknown read_file result".to_string()
    } else {
        hints
    };
    if anchors {
        format!(
            "Anchored file content was compacted before model context: {anchor}.\nRecovery: do not repeat the same full read. Rerun read_file with start_line and end_line for the exact range needed, and keep include_anchors=true when you need current full-line anchors for edit_file."
        )
    } else {
        format!(
            "File content was compacted before model context: {anchor}.\nRecovery: do not repeat the same full read. Rerun read_file with start_line and end_line for the exact range needed; use search first if you need line numbers. Do not claim these contents were inspected until that specific range is visible."
        )
    }
}

fn compact_file_change(profile: &FileChangeProfile) -> String {
    let changed = profile.files.len();
    let paths = profile
        .files
        .iter()
        .map(|file| file.path.as_str())
        .take(5)
        .collect::<Vec<_>>()
        .join(", ");
    let suffix = if changed > 5 { ", ..." } else { "" };
    let target = if paths.is_empty() {
        "no file paths".to_string()
    } else {
        format!("{paths}{suffix}")
    };
    format!(
        "File changes compacted: {changed} file(s), {target}.\nRecovery: inspect the changed file paths if the contents are needed again."
    )
}

fn compact_retrieval(tool_name: &str, profile: &RetrievalProfile, max_anchors: usize) -> String {
    let label = if tool_name.trim().is_empty() {
        "RetrievalSearch"
    } else {
        tool_name.trim()
    };
    let subject = profile.subject.trim();
    let counts = match (profile.total, profile.shown) {
        (Some(total), Some(shown)) => format!(" total={total}; shown={shown}"),
        (Some(total), None) => format!(" total={total}"),
        (None, Some(shown)) => format!(" shown={shown}"),
        (None, None) => String::new(),
    };
    let mut summary_parts = Vec::new();
    if !subject.is_empty() {
        summary_parts.push(subject.to_string());
    }
    if !counts.trim().is_empty() {
        summary_parts.push(counts.trim().to_string());
    }
    let mut lines = if summary_parts.is_empty() {
        vec![format!("{label} compacted.")]
    } else {
        vec![format!("{label} compacted: {}.", summary_parts.join("; "))]
    };

    for anchor in profile
        .anchors
        .iter()
        .filter_map(RetrievalAnchor::compact_line)
        .take(max_anchors)
    {
        if !lines.iter().any(|line| line == &anchor) {
            lines.push(anchor);
        }
    }

    let retry = format!("rerun {tool_name} with a narrower query");
    lines.push(format!(
        "Recovery: narrow the request with the shown path/scope, read_file the referenced path/range, or {retry}."
    ));
    lines.join("\n")
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub content: String,
    pub is_error: bool,
    pub metadata: Option<Value>,
    pub output_profile: ToolOutputProfile,
    pub presentation: Option<ToolPresentation>,
    pub signal: Option<ToolResultSignal>,
    pub retry_policy: ToolRetryPolicy,
    pub model_guidance: Option<String>,
}

/// A typed runtime signal produced by a tool result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolResultSignal {
    /// A plan was submitted for review.
    PlanSubmitted(PlanProposal),
}

/// How the agent should treat a failed tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRetryPolicy {
    /// Runtime failure where retrying with adjusted context may help.
    Retryable,
    /// Tool arguments violated the contract; do not repeat the same call.
    ContractRejected,
    /// Tool is unavailable or hidden in the current mode.
    PolicyDenied,
}

impl ToolRetryPolicy {
    /// Stable label for traces and tool result details.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retryable => "retryable",
            Self::ContractRejected => "contract_rejected",
            Self::PolicyDenied => "policy_denied",
        }
    }
}

impl ToolResult {
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,
            presentation: None,
            signal: None,
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,
            presentation: None,
            signal: None,
            retry_policy: ToolRetryPolicy::Retryable,
            model_guidance: None,
        }
    }

    #[must_use]
    pub fn with_metadata(mut self, meta: Value) -> Self {
        self.metadata = Some(meta);
        self
    }

    #[must_use]
    pub fn with_output_profile(mut self, profile: ToolOutputProfile) -> Self {
        self.output_profile = profile;
        self
    }

    /// Stores presentation metadata for transcript rendering.
    #[must_use]
    pub fn with_presentation(mut self, presentation: ToolPresentation) -> Self {
        self.presentation = Some(presentation);
        self
    }

    /// Stores a typed runtime signal for the agent runner.
    #[must_use]
    pub fn with_signal(mut self, signal: ToolResultSignal) -> Self {
        self.signal = Some(signal);
        self
    }

    /// Returns a submitted plan carried by this result.
    #[must_use]
    pub fn plan_submission(&self) -> Option<&PlanProposal> {
        match &self.signal {
            Some(ToolResultSignal::PlanSubmitted(plan)) => Some(plan),
            None => None,
        }
    }

    /// Returns presentation metadata, defaulting to the tool catalog presentation.
    #[must_use]
    pub fn presentation_or(&self, default: ToolPresentation) -> ToolPresentation {
        match self.presentation.clone() {
            Some(presentation) => presentation.merge_defaults(default),
            None => default,
        }
    }

    /// Ensures this result carries presentation metadata.
    #[must_use]
    pub fn with_default_presentation(mut self, default: ToolPresentation) -> Self {
        self.presentation = Some(self.presentation_or(default));
        self
    }

    #[must_use]
    pub fn with_retry_policy(mut self, retry_policy: ToolRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Stores model-only guidance for retry and recovery behavior.
    #[must_use]
    pub fn with_model_guidance(mut self, guidance: impl Into<String>) -> Self {
        let guidance = guidance.into();
        if !guidance.trim().is_empty() {
            self.model_guidance = Some(guidance);
        }
        self
    }

    #[must_use]
    pub fn details(&self) -> Value {
        let mut details = self.metadata.clone().unwrap_or(Value::Null);
        self.output_profile.write_to_details(&mut details);
        if let Some(presentation) = &self.presentation {
            presentation.write_to_details(&mut details);
        }
        if self.is_error && self.retry_policy != ToolRetryPolicy::Retryable {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    "retry_policy".to_string(),
                    Value::String(self.retry_policy.as_str().to_string()),
                );
            }
        }
        if let Some(guidance) = self
            .model_guidance
            .as_deref()
            .filter(|guidance| !guidance.trim().is_empty())
        {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    TOOL_RESULT_MODEL_GUIDANCE_KEY.to_string(),
                    Value::String(guidance.to_string()),
                );
            }
        }
        details
    }
}

// ─── Tool context ────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct ToolContext {
    pub working_dir: PathBuf,
    pub session_id: String,
    pub permission_scope_id: String,
    pub cancel_token: tokio_util::sync::CancellationToken,
    pub permissions: Arc<dyn permissions::PermissionPolicy>,
    pub permission_grants: permissions::PermissionGrantStore,
    pub task_store: tasks::TaskStore,
    pub tool_runtime: ToolRuntimeState,
    pub mcp_manager: Option<Arc<McpManager>>,
    pub extensions: Extensions,
}

/// Built-in tool names used in policy and delegation filters.
pub mod tool_names {
    pub const READ_FILE: &str = "read_file";
    pub const WRITE: &str = "write_to_file";
    pub const EDIT_FILE: &str = "edit_file";
    pub const REPLACE_SYMBOL: &str = "replace_symbol";
    pub const GLOB: &str = "search_paths_by_glob";
    pub const GREP: &str = "search_contents_by_grep";
    pub const CODE_SEARCH: &str = "search_code";
    pub const LSP: &str = "lsp";
    pub const SKILL: &str = "read_skill";
    pub const NOTEBOOK_EDIT: &str = "edit_notebook";
    pub const BASH: &str = "bash";
    pub const POWERSHELL: &str = "powershell";
    pub const WEB_FETCH: &str = "fetch_url";
    pub const WEB_SEARCH: &str = "search_web";
    pub const EXA_SEARCH: &str = "search_exa";
    pub const UPDATE_STATUS: &str = "update_status";
    pub const SUBMIT_PLAN: &str = "submit_plan";
    pub const INTERMEDIATE_ANSWER: &str = "intermediate_answer";
    pub const CRON_CREATE: &str = "create_cron";
    pub const CRON_LIST: &str = "list_crons";
    pub const CRON_DELETE: &str = "delete_cron";
    pub const SLEEP: &str = "sleep";
    pub const REMOTE_TRIGGER: &str = "remote_trigger";
    pub const SEND_MESSAGE: &str = "send_message";
    pub const ASK_USER: &str = "ask_user";
    pub const SYNTHETIC_OUTPUT: &str = "synthetic_output";
    pub const CONFIG: &str = "config";
    pub const TASK_CREATE: &str = "create_task";
    pub const TASK_GET: &str = "get_task";
    pub const TASK_UPDATE: &str = "update_task";
    pub const TASK_LIST: &str = "list_tasks";
    pub const TASK_STOP: &str = "stop_task";
    pub const TASK_OUTPUT: &str = "task_output";
    pub const ENTER_WORKTREE: &str = "enter_worktree";
    pub const EXIT_WORKTREE: &str = "exit_worktree";

    pub const DIRECT_USER_MESSAGE_TOOLS: &[&str] = &[SEND_MESSAGE, ASK_USER, SYNTHETIC_OUTPUT];
}

/// Type-map for injecting custom data into the tool context.
#[derive(Clone, Default)]
pub struct Extensions {
    data: Arc<dashmap::DashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>,
}

impl Extensions {
    pub fn insert<T: Send + Sync + 'static>(&self, val: T) {
        self.data.insert(std::any::TypeId::of::<T>(), Arc::new(val));
    }

    #[must_use]
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.data
            .get(&std::any::TypeId::of::<T>())
            .and_then(|v| Arc::clone(v.value()).downcast::<T>().ok())
    }
}

// ─── Runtime state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub cwd: Option<PathBuf>,
    pub env_vars: HashMap<String, String>,
}

/// Owned state shared by tools in one agent runtime.
#[derive(Clone, Default)]
pub struct ToolRuntimeState {
    planning: PlanningRuntimeState,
    inboxes: Arc<dashmap::DashMap<String, Vec<send_message::InboxMessage>>>,
    triggers: Arc<dashmap::DashMap<String, Vec<remote_trigger::TriggerEvent>>>,
    crons: Arc<dashmap::DashMap<String, cron::CronEntry>>,
    shell_state: Arc<dashmap::DashMap<String, Arc<parking_lot::Mutex<ShellState>>>>,
    background_processes: Arc<dashmap::DashMap<String, Vec<BackgroundProcess>>>,
    snapshots:
        Arc<dashmap::DashMap<String, Arc<parking_lot::Mutex<file_snapshot::SnapshotManager>>>>,
    ask_user_requests: Arc<dashmap::DashMap<String, Arc<AskUserPending>>>,
    line_anchor_state: line_anchors::LineAnchorStore,
    file_context: file_context::FileContextStore,
}

/// Background process started by an agent shell tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundProcess {
    pub pid: u32,
    pub cwd: String,
    pub command: String,
    pub log_path: PathBuf,
}

#[derive(Clone, Default)]
struct PlanningRuntimeState {
    status_updates: Arc<dashmap::DashMap<String, status_update::StatusSnapshot>>,
    plan_modes: Arc<dashmap::DashMap<String, bool>>,
    plan_files: Arc<dashmap::DashMap<String, PlanFileArtifact>>,
}

/// The saved plan artifact currently owned by a planning session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanFileArtifact {
    path: PathBuf,
    name: Option<String>,
}

impl PlanFileArtifact {
    /// Creates a saved plan artifact reference.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, name: Option<String>) -> Self {
        Self {
            path: path.into(),
            name: name.and_then(|name| {
                let name = name.trim().to_string();
                (!name.is_empty()).then_some(name)
            }),
        }
    }

    /// Returns the artifact path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the display/fallback plan name, when known.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

struct AskUserPending {
    questions: Vec<ask_user::AskUserQuestion>,
    response_tx: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<String>>>,
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a pending `ask_user` request for a session.
    ///
    /// # Errors
    ///
    /// Returns an error when the session is already awaiting a user response.
    pub fn begin_ask_user(
        &self,
        session_id: &str,
        questions: Vec<ask_user::AskUserQuestion>,
    ) -> std::result::Result<tokio::sync::oneshot::Receiver<String>, String> {
        if self.ask_user_requests.contains_key(session_id) {
            return Err("ask_user is already awaiting a response for this session".to_string());
        }
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        self.ask_user_requests.insert(
            session_id.to_string(),
            Arc::new(AskUserPending {
                questions,
                response_tx: parking_lot::Mutex::new(Some(response_tx)),
            }),
        );
        Ok(response_rx)
    }

    /// Answers the pending `ask_user` request for a session.
    ///
    /// Returns `false` when no request is pending or the waiter was cancelled.
    pub fn answer_ask_user(&self, session_id: &str, response: impl Into<String>) -> bool {
        let Some((_, pending)) = self.ask_user_requests.remove(session_id) else {
            return false;
        };
        let Some(response_tx) = pending.response_tx.lock().take() else {
            return false;
        };
        response_tx.send(response.into()).is_ok()
    }

    /// Returns the currently pending `ask_user` questions for a session.
    #[must_use]
    pub fn pending_ask_user_questions(
        &self,
        session_id: &str,
    ) -> Option<Vec<ask_user::AskUserQuestion>> {
        self.ask_user_requests
            .get(session_id)
            .map(|pending| pending.questions.clone())
    }

    /// Clears a pending `ask_user` request without sending a response.
    pub fn clear_ask_user(&self, session_id: &str) {
        self.ask_user_requests.remove(session_id);
    }

    /// Replaces the status snapshot for a session.
    pub fn set_status_update(&self, session_id: &str, snapshot: status_update::StatusSnapshot) {
        self.planning
            .status_updates
            .insert(session_id.to_string(), snapshot);
    }

    /// Returns the status snapshot for a session.
    #[must_use]
    pub fn get_status_update(&self, session_id: &str) -> Option<status_update::StatusSnapshot> {
        self.planning
            .status_updates
            .get(session_id)
            .map(|snapshot| snapshot.clone())
    }

    /// Clears the status snapshot for a session.
    pub fn clear_status_update(&self, session_id: &str) {
        self.planning.status_updates.remove(session_id);
    }

    /// Records the saved plan file for a planning session.
    pub fn set_plan_file(&self, session_id: &str, artifact: PlanFileArtifact) {
        self.planning
            .plan_files
            .insert(session_id.to_string(), artifact);
    }

    /// Returns the saved plan file for a planning session.
    #[must_use]
    pub fn plan_file(&self, session_id: &str) -> Option<PlanFileArtifact> {
        self.planning
            .plan_files
            .get(session_id)
            .map(|artifact| artifact.clone())
    }

    /// Clears the saved plan file for a planning session.
    pub fn clear_plan_file(&self, session_id: &str) {
        self.planning.plan_files.remove(session_id);
    }

    /// Reconciles model-visible line anchors for a file in this session.
    ///
    /// # Errors
    ///
    /// Returns an error when the file is too large for anchored tracking.
    pub fn reconcile_line_anchors(
        &self,
        session_id: &str,
        path: &std::path::Path,
        lines: &[String],
    ) -> Result<Vec<String>, line_anchors::AnchorStateError> {
        self.line_anchor_state.reconcile(session_id, path, lines)
    }

    /// Returns true when line anchors exist for the file in this session.
    #[must_use]
    pub fn has_line_anchor_state(&self, session_id: &str, path: &std::path::Path) -> bool {
        self.line_anchor_state.has_document(session_id, path)
    }

    /// Records the latest file content that was visible to or written by tools.
    pub fn record_file_context(
        &self,
        session_id: &str,
        path: &Path,
        content: &str,
        source: FileContextSource,
    ) {
        self.file_context
            .record_content(session_id, path, content, source);
    }

    /// Marks an in-flight file write as Mimir-owned for watcher reconciliation.
    #[must_use]
    pub fn begin_mimir_file_write(
        &self,
        session_id: &str,
        path: &Path,
    ) -> file_context::MimirFileWriteGuard {
        self.file_context.begin_mimir_write(session_id, path)
    }

    /// Records the latest file context from a precomputed fingerprint.
    pub fn record_file_context_fingerprint(
        &self,
        session_id: &str,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
    ) {
        self.file_context
            .record_fingerprint(session_id, path, content_fingerprint, source, false);
    }

    /// Rebuilds tracked file context for a session from persisted records.
    pub fn restore_file_contexts(
        &self,
        session_id: &str,
        records: impl IntoIterator<Item = FileContextRecord>,
    ) {
        self.file_context.restore_session(session_id, records);
    }

    /// Detects tracked files whose on-disk content changed since last observation.
    pub fn refresh_file_context_staleness(&self, session_id: &str) {
        self.file_context.refresh_stale_files(session_id);
    }

    /// Returns latest tracked file context records for snapshotting.
    #[must_use]
    pub fn file_context_snapshot(&self, session_id: &str) -> Vec<FileContextRecord> {
        self.file_context.snapshot(session_id)
    }

    /// Drains newly observed file context records for persistence.
    #[must_use]
    pub fn drain_file_context_records(&self, session_id: &str) -> Vec<FileContextRecord> {
        self.file_context.drain_pending(session_id)
    }

    /// Requeues file context records that could not be persisted.
    pub fn requeue_file_context_records(&self, session_id: &str, records: Vec<FileContextRecord>) {
        self.file_context.requeue_pending_front(session_id, records);
    }

    /// Returns tracked files whose on-disk content no longer matches tool context.
    #[must_use]
    pub fn stale_file_context_paths(&self, session_id: &str) -> Vec<PathBuf> {
        self.file_context.stale_paths(session_id)
    }

    /// Adds an inbox message for a session.
    pub fn push_inbox(&self, session_id: &str, message: send_message::InboxMessage) {
        self.inboxes
            .entry(session_id.to_string())
            .or_default()
            .push(message);
    }

    /// Drains all inbox messages for a session.
    #[must_use]
    pub fn drain_inbox(&self, session_id: &str) -> Vec<send_message::InboxMessage> {
        self.inboxes
            .remove(session_id)
            .map(|(_, messages)| messages)
            .unwrap_or_default()
    }

    /// Returns pending inbox messages without consuming them.
    #[must_use]
    pub fn peek_inbox(&self, session_id: &str) -> Vec<send_message::InboxMessage> {
        self.inboxes
            .get(session_id)
            .map(|messages| messages.clone())
            .unwrap_or_default()
    }

    /// Adds a trigger event for a session.
    pub fn push_trigger(&self, session_id: &str, event: remote_trigger::TriggerEvent) {
        self.triggers
            .entry(session_id.to_string())
            .or_default()
            .push(event);
    }

    /// Drains trigger events for a session.
    #[must_use]
    pub fn drain_triggers(&self, session_id: &str) -> Vec<remote_trigger::TriggerEvent> {
        self.triggers
            .remove(session_id)
            .map(|(_, events)| events)
            .unwrap_or_default()
    }

    /// Sets plan-mode state for a session.
    pub fn set_plan_mode(&self, session_id: &str, active: bool) {
        if active {
            self.planning
                .plan_modes
                .insert(session_id.to_string(), true);
        } else {
            self.planning.plan_modes.remove(session_id);
        }
    }

    /// Returns whether plan mode is active for a session.
    #[must_use]
    pub fn is_plan_mode(&self, session_id: &str) -> bool {
        self.planning
            .plan_modes
            .get(session_id)
            .is_some_and(|active| *active)
    }

    /// Inserts a cron entry.
    pub fn insert_cron(&self, entry: cron::CronEntry) {
        self.crons.insert(entry.id.clone(), entry);
    }

    /// Lists all cron entries in this runtime.
    #[must_use]
    pub fn list_crons(&self) -> Vec<cron::CronEntry> {
        self.crons
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Removes a cron entry.
    #[must_use]
    pub fn remove_cron(&self, id: &str) -> Option<cron::CronEntry> {
        self.crons.remove(id).map(|(_, entry)| entry)
    }

    /// Clears all cron entries.
    pub fn clear_crons(&self) {
        self.crons.clear();
    }

    /// Returns shell state for a session.
    #[must_use]
    pub fn session_shell_state(&self, session_id: &str) -> Arc<parking_lot::Mutex<ShellState>> {
        self.shell_state
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(ShellState::default())))
            .clone()
    }

    /// Tracks a background process started by this runtime.
    pub fn track_background_process(&self, session_id: &str, process: BackgroundProcess) {
        self.background_processes
            .entry(session_id.to_string())
            .or_default()
            .push(process);
    }

    /// Returns background processes started by this runtime.
    #[must_use]
    pub fn background_processes(&self, session_id: &str) -> Vec<BackgroundProcess> {
        self.background_processes
            .get(session_id)
            .map(|processes| processes.clone())
            .unwrap_or_default()
    }

    /// Clears shell state for a session.
    pub fn clear_session_shell_state(&self, session_id: &str) {
        self.shell_state.remove(session_id);
        if let Some((_, processes)) = self.background_processes.remove(session_id) {
            cleanup_background_processes(&processes);
        }
    }

    /// Returns snapshot state for a session.
    #[must_use]
    pub fn session_snapshots(
        &self,
        session_id: &str,
    ) -> Arc<parking_lot::Mutex<file_snapshot::SnapshotManager>> {
        self.snapshots
            .entry(session_id.to_string())
            .or_insert_with(|| {
                Arc::new(parking_lot::Mutex::new(
                    file_snapshot::SnapshotManager::new(),
                ))
            })
            .clone()
    }
}

fn cleanup_background_processes(processes: &[BackgroundProcess]) {
    #[cfg(unix)]
    {
        for process in processes {
            let Ok(pid) = i32::try_from(process.pid) else {
                continue;
            };
            let _ = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(pid),
                nix::sys::signal::Signal::SIGTERM,
            );
        }
    }
    #[cfg(not(unix))]
    {
        let _ = processes;
    }
}

// ─── Built-in tool sets ──────────────────────────────────────────────────────

/// All built-in tools.
#[must_use]
pub fn all() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools.extend(planning());
    tools.extend(scheduling());
    tools.extend(orchestration());
    tools.push(Box::new(ask_user::AskUserQuestionTool));
    tools.push(Box::new(synthetic_output::SyntheticOutputTool));
    tools.push(Box::new(config_tool::ConfigTool));
    tools
}

/// Default coding-oriented tools (filesystem + shell + web).
#[must_use]
pub fn coding() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools
        .into_iter()
        .filter(|tool| tool.use_scope().visible_in_default_mode())
        .collect()
}

/// File system tools: `read_file`, `write_to_file`, `edit_file`,
/// `replace_symbol`, `search_paths_by_glob`, `search_contents_by_grep`,
/// `search_code`, `edit_notebook`.
#[must_use]
pub fn filesystem() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(file_read::ReadFileTool),
        Box::new(file_write::FileWriteTool),
        Box::new(anchor_edit::EditFileTool),
        Box::new(replace_symbol::ReplaceSymbolTool),
        Box::new(glob_tool::GlobTool),
        Box::new(grep_tool::GrepTool),
        Box::new(code_search::CodeSearchTool::new()),
        Box::new(notebook_edit::NotebookEditTool),
    ]
}

/// Shell tools: `bash`, and Windows-only `powershell`.
#[must_use]
pub fn shell() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(bash::BashTool),
        Box::new(powershell::PowerShellTool),
    ]
}

/// Web tools: `fetch_url`, `search_web`, `search_exa`.
#[must_use]
pub fn web() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(web_fetch::WebFetchTool),
        Box::new(web_search::WebSearchTool),
        Box::new(exa_search::ExaSearchTool),
    ]
}

/// Planning tools: `update_status`, `submit_plan`, `intermediate_answer`.
#[must_use]
pub fn planning() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(status_update::StatusUpdateTool),
        Box::new(submit_plan::SubmitPlanTool),
        Box::new(intermediate_answer::IntermediateAnswerTool),
    ]
}

/// Scheduling tools: cron create/list/delete, `Sleep`, `RemoteTrigger`.
#[must_use]
pub fn scheduling() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(cron::CronCreateTool),
        Box::new(cron::CronListTool),
        Box::new(cron::CronDeleteTool),
        Box::new(sleep::SleepTool),
        Box::new(remote_trigger::RemoteTriggerTool),
    ]
}

/// Orchestration tools: `send_message`, task tools, worktree tools.
#[must_use]
pub fn orchestration() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(send_message::SendMessageTool),
        Box::new(tasks::TaskCreateTool),
        Box::new(tasks::TaskGetTool),
        Box::new(tasks::TaskUpdateTool),
        Box::new(tasks::TaskListTool),
        Box::new(tasks::TaskStopTool),
        Box::new(tasks::TaskOutputTool),
        Box::new(worktree::EnterWorktreeTool),
        Box::new(worktree::ExitWorktreeTool),
    ]
}

/// No tools (for pure chat agents).
#[must_use]
pub fn none() -> Vec<Box<dyn Tool>> {
    vec![]
}
