//! Curated adapters for codebase-memory MCP tools.

use crate::tool_primitives::git;
use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRetryPolicy, tool_names,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

mod format;
pub mod protocol;

const SEARCH_GRAPH_TOOL: &str = "search_graph";
const SEARCH_CODE_TOOL: &str = "search_code";
const TRACE_PATH_TOOL: &str = "trace_path";
const GET_CODE_SNIPPET_TOOL: &str = "get_code_snippet";

/// Finds indexed symbols, concepts, routes, and feature flows.
#[derive(Debug, Clone, Copy, Default)]
pub struct FindCodeTool;

/// Searches exact text and path-scoped indexed file contents.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchTextTool;

/// Traces callers, callees, data flow, and cross-service paths.
#[derive(Debug, Clone, Copy, Default)]
pub struct TraceSymbolTool;

/// Opens indexed source for a known qualified symbol.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenSymbolTool;

/// Returns the complete Codebase Mode toolset.
#[must_use]
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(FindCodeTool),
        Box::new(TraceSymbolTool),
        Box::new(OpenSymbolTool),
        Box::new(SearchTextTool),
    ]
}

struct CodebaseMemoryClient<'a> {
    ctx: &'a ToolContext,
    root: PathBuf,
    project: String,
}

impl<'a> CodebaseMemoryClient<'a> {
    async fn for_context(ctx: &'a ToolContext) -> Result<Self, String> {
        if ctx.mcp_manager.is_none() {
            return Err(
                "Codebase Mode is enabled, but the codebase sidecar is not connected".into(),
            );
        }

        let root = git::repo_root(&ctx.working_dir)
            .await
            .unwrap_or_else(|| ctx.working_dir.clone());
        Ok(Self {
            ctx,
            root: root.clone(),
            project: project_name_for_path(&root),
        })
    }

    async fn call(&self, public_tool: &str, mcp_tool: &str, args: Value) -> ToolResult {
        let Some(manager) = &self.ctx.mcp_manager else {
            return ToolResult::error(
                "Codebase Mode is enabled, but the codebase sidecar is not connected",
            );
        };

        match manager.call_tool(mcp_tool, Some(args.clone())).await {
            Ok(output) => format::tool_result_from_output(
                public_tool,
                mcp_tool,
                &self.project,
                &args,
                &output,
            ),
            Err(error) => ToolResult::error(format::codebase_tool_error(mcp_tool, &error)),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GraphInput {
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    name_pattern: Option<String>,
    #[serde(default)]
    qn_pattern: Option<String>,
    #[serde(default)]
    semantic_query: Option<Vec<String>>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    file_pattern: Option<String>,
    #[serde(default)]
    relationship: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    min_degree: Option<u64>,
    #[serde(default)]
    max_degree: Option<u64>,
    #[serde(default)]
    exclude_entry_points: Option<bool>,
    #[serde(default)]
    include_connected: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct TextInput {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    path_filter: Option<String>,
    #[serde(default)]
    regex: Option<bool>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    file_pattern: Option<String>,
    #[serde(default)]
    context: Option<u64>,
    #[serde(default)]
    limit: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TraceInput {
    function_name: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    depth: Option<u64>,
    #[serde(default)]
    parameter_name: Option<String>,
    #[serde(default)]
    include_tests: Option<bool>,
    #[serde(default)]
    risk_labels: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OpenInput {
    #[serde(default)]
    qualified_name: Option<String>,
    #[serde(default)]
    file_path: Option<String>,
    #[serde(default)]
    include_neighbors: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodebaseToolKind {
    FindCode,
    SearchText,
    OpenSymbol,
    TraceSymbol,
}

impl CodebaseToolKind {
    const fn name(self) -> &'static str {
        match self {
            Self::FindCode => tool_names::CODEBASE_FIND_CODE,
            Self::SearchText => tool_names::CODEBASE_SEARCH_TEXT,
            Self::OpenSymbol => tool_names::CODEBASE_OPEN_SYMBOL,
            Self::TraceSymbol => tool_names::CODEBASE_TRACE_SYMBOL,
        }
    }

    const fn mcp_name(self) -> &'static str {
        match self {
            Self::FindCode => SEARCH_GRAPH_TOOL,
            Self::SearchText => SEARCH_CODE_TOOL,
            Self::OpenSymbol => GET_CODE_SNIPPET_TOOL,
            Self::TraceSymbol => TRACE_PATH_TOOL,
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::FindCode => {
                "First-choice Codebase Mode discovery for functions, methods, classes, routes, variables, concepts, and feature flows. Use before shell/file fallback. For trace recovery, pass the returned recovery name_pattern, then copy the exact qualified_name/open handle."
            }
            Self::SearchText => {
                "Codebase Mode exact-text search for strings, errors, config values, docs, and path-scoped text. Prefer over Bash/Grep for repository text discovery. Open/read returned anchors before broadening again."
            }
            Self::OpenSymbol => {
                "Open indexed source using an exact open handle from find_code or search_text. Do not construct handles. Use opened source as evidence for final answers and plans."
            }
            Self::TraceSymbol => {
                "Trace callers, callees, data flow, or cross-service paths. Use only after search/open identifies an exact qualified_name/open handle. If not found, run find_code with the recovery name_pattern and retry with the returned exact handle."
            }
        }
    }

    fn presentation(self) -> ToolPresentation {
        let labels = match self {
            Self::FindCode => ToolDisplayLabels::new()
                .running("Searching code graph")
                .success("Searched code graph")
                .no_matches("No code graph matches")
                .error("Code graph search failed"),
            Self::SearchText => ToolDisplayLabels::new()
                .running("Searching text")
                .success("Searched text")
                .no_matches("No text matches")
                .error("Text search failed"),
            Self::OpenSymbol => ToolDisplayLabels::new()
                .running("Opening symbol")
                .success("Opened symbol")
                .error("Symbol open failed"),
            Self::TraceSymbol => ToolDisplayLabels::new()
                .running("Tracing symbol")
                .success("Traced symbol")
                .no_matches("No trace results")
                .error("Symbol trace failed"),
        };
        ToolPresentation::new(crate::ToolDisplayKind::Codebase).with_labels(labels)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "tool schemas are literal provider contracts kept beside dispatch metadata"
    )]
    fn input_schema(self) -> Value {
        match self {
            Self::FindCode => json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Natural-language or keyword search for symbols, routes, concepts, and flows"
                    },
                    "name_pattern": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Regex against symbol/function/class names"
                    },
                    "qn_pattern": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Regex against fully qualified names"
                    },
                    "semantic_query": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "minItems": 1,
                        "description": "Keyword array for semantic search"
                    },
                    "label": {
                        "type": "string",
                        "description": "Optional indexed item label such as Function, Method, Class, Route"
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Optional file path regex/pattern for indexed code"
                    },
                    "relationship": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1 },
                    "offset": { "type": "integer", "minimum": 0 },
                    "min_degree": { "type": "integer", "minimum": 0 },
                    "max_degree": { "type": "integer", "minimum": 0 },
                    "exclude_entry_points": { "type": "boolean" },
                    "include_connected": { "type": "boolean" }
                },
                "anyOf": [
                    { "required": ["query"] },
                    { "required": ["name_pattern"] },
                    { "required": ["qn_pattern"] },
                    { "required": ["semantic_query"] }
                ]
            }),
            Self::SearchText => json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Exact text or regex pattern to search"
                    },
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Preferred workspace-relative file/folder path; converted to an anchored path_filter regex"
                    },
                    "path_filter": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Advanced explicit regex for workspace-relative file paths; if both path and path_filter are provided, path_filter wins"
                    },
                    "regex": { "type": "boolean" },
                    "mode": {
                        "type": "string",
                        "enum": ["compact", "full", "files"],
                        "description": "Output detail level"
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Optional grep include glob such as *.rs"
                    },
                    "context": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1 }
                },
                "required": ["pattern"]
            }),
            Self::OpenSymbol => json!({
                "type": "object",
                "properties": {
                    "qualified_name": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Exact value from an `open:` anchor"
                    },
                    "include_neighbors": {
                        "type": "boolean",
                        "description": "Include nearby graph context"
                    }
                },
                "required": ["qualified_name"]
            }),
            Self::TraceSymbol => json!({
                "type": "object",
                "properties": {
                    "function_name": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Function, method, or fully qualified symbol name to trace"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["calls", "data_flow", "cross_service"]
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["inbound", "outbound", "both"]
                    },
                    "depth": { "type": "integer", "minimum": 1 },
                    "parameter_name": { "type": "string" },
                    "include_tests": { "type": "boolean" },
                    "risk_labels": { "type": "boolean" }
                },
                "required": ["function_name"]
            }),
        }
    }

    fn build_args(self, client: &CodebaseMemoryClient<'_>, input: Value) -> Result<Value, String> {
        match self {
            Self::FindCode => graph_args(&client.project, &decode_input(input)?),
            Self::SearchText => text_args(&client.project, &client.root, &decode_input(input)?),
            Self::OpenSymbol => open_args(&client.project, &decode_input(input)?),
            Self::TraceSymbol => trace_args(&client.project, &decode_input(input)?),
        }
    }
}

async fn execute_codebase_tool(
    kind: CodebaseToolKind,
    input: Value,
    ctx: &ToolContext,
) -> ToolResult {
    let client = match CodebaseMemoryClient::for_context(ctx).await {
        Ok(client) => client,
        Err(error) => return ToolResult::error(error),
    };
    let args = match kind.build_args(&client, input) {
        Ok(args) => args,
        Err(error) => return codebase_contract_error(error),
    };

    client.call(kind.name(), kind.mcp_name(), args).await
}

fn decode_input<T: DeserializeOwned>(input: Value) -> Result<T, String> {
    serde_json::from_value(input).map_err(|error| format!("Invalid input: {error}"))
}

macro_rules! impl_codebase_tool {
    ($tool:ty, $kind:expr) => {
        #[async_trait]
        impl Tool for $tool {
            fn name(&self) -> &str {
                $kind.name()
            }

            fn display_kind(&self) -> crate::ToolDisplayKind {
                crate::ToolDisplayKind::Codebase
            }

            fn presentation(&self) -> ToolPresentation {
                $kind.presentation()
            }

            fn description(&self) -> &str {
                $kind.description()
            }

            fn input_schema(&self) -> Value {
                $kind.input_schema()
            }

            fn permission_level(&self) -> PermissionLevel {
                PermissionLevel::ReadOnly
            }

            fn category(&self) -> ToolCategory {
                ToolCategory::Mcp
            }

            async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
                execute_codebase_tool($kind, input, ctx).await
            }
        }
    };
}

impl_codebase_tool!(FindCodeTool, CodebaseToolKind::FindCode);
impl_codebase_tool!(SearchTextTool, CodebaseToolKind::SearchText);
impl_codebase_tool!(OpenSymbolTool, CodebaseToolKind::OpenSymbol);
impl_codebase_tool!(TraceSymbolTool, CodebaseToolKind::TraceSymbol);

struct McpArgs {
    inner: Map<String, Value>,
}

impl McpArgs {
    fn new(project: &str) -> Self {
        let mut inner = Map::new();
        inner.insert("project".to_string(), Value::String(project.to_string()));
        Self { inner }
    }

    fn string(&mut self, key: &str, value: impl Into<String>) {
        self.inner
            .insert(key.to_string(), Value::String(value.into()));
    }

    fn optional_string(&mut self, key: &str, value: Option<&str>) {
        if let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) {
            self.string(key, value);
        }
    }

    fn optional_u64(&mut self, key: &str, value: Option<u64>) {
        if let Some(value) = value {
            self.inner.insert(key.to_string(), Value::from(value));
        }
    }

    fn optional_bool(&mut self, key: &str, value: Option<bool>) {
        if let Some(value) = value {
            self.inner.insert(key.to_string(), Value::from(value));
        }
    }

    fn optional_strings(&mut self, key: &str, values: Option<&[String]>) {
        let Some(values) = values else {
            return;
        };
        let values = values
            .iter()
            .filter_map(|value| {
                let value = value.trim();
                (!value.is_empty()).then(|| Value::String(value.to_string()))
            })
            .collect::<Vec<_>>();
        if !values.is_empty() {
            self.inner.insert(key.to_string(), Value::Array(values));
        }
    }

    fn contains_key(&self, key: &str) -> bool {
        self.inner.contains_key(key)
    }

    fn finish(self) -> Value {
        Value::Object(self.inner)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextSearchMode {
    Compact,
    Full,
    Files,
}

impl TextSearchMode {
    fn parse_optional(mode: Option<&str>) -> Result<Option<Self>, String> {
        let Some(mode) = mode.map(str::trim).filter(|mode| !mode.is_empty()) else {
            return Ok(None);
        };
        match mode {
            "compact" | "content" | "text" => Ok(Some(Self::Compact)),
            "full" => Ok(Some(Self::Full)),
            "files" => Ok(Some(Self::Files)),
            _ => Err("mode must be compact, full, or files".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Full => "full",
            Self::Files => "files",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceDirection {
    Inbound,
    Outbound,
    Both,
}

impl TraceDirection {
    fn parse_optional(direction: Option<&str>) -> Result<Option<Self>, String> {
        let Some(direction) = direction
            .map(str::trim)
            .filter(|direction| !direction.is_empty())
        else {
            return Ok(None);
        };
        match direction.to_ascii_lowercase().as_str() {
            "inbound" | "caller" | "callers" => Ok(Some(Self::Inbound)),
            "outbound" | "callee" | "callees" => Ok(Some(Self::Outbound)),
            "both" => Ok(Some(Self::Both)),
            _ => Err("direction must be inbound, outbound, or both".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Inbound => "inbound",
            Self::Outbound => "outbound",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceMode {
    Calls,
    DataFlow,
    CrossService,
}

impl TraceMode {
    fn parse_optional(mode: Option<&str>) -> Result<Option<Self>, String> {
        let Some(mode) = mode.map(str::trim).filter(|mode| !mode.is_empty()) else {
            return Ok(None);
        };
        match mode {
            "calls" => Ok(Some(Self::Calls)),
            "data_flow" => Ok(Some(Self::DataFlow)),
            "cross_service" => Ok(Some(Self::CrossService)),
            _ => Err("mode must be calls, data_flow, or cross_service".to_string()),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Calls => "calls",
            Self::DataFlow => "data_flow",
            Self::CrossService => "cross_service",
        }
    }
}

fn graph_args(project: &str, input: &GraphInput) -> Result<Value, String> {
    let mut args = McpArgs::new(project);
    args.optional_string("query", input.query.as_deref());
    args.optional_string("name_pattern", input.name_pattern.as_deref());
    args.optional_string("qn_pattern", input.qn_pattern.as_deref());
    args.optional_string("label", input.label.as_deref());
    args.optional_string("file_pattern", input.file_pattern.as_deref());
    if let Some(relationship) = normalized_graph_relationship(input.relationship.as_deref()) {
        args.string("relationship", relationship);
    }
    args.optional_u64("limit", input.limit);
    args.optional_u64("offset", input.offset);
    args.optional_u64("min_degree", input.min_degree);
    args.optional_u64("max_degree", input.max_degree);
    args.optional_bool("exclude_entry_points", input.exclude_entry_points);
    args.optional_bool("include_connected", input.include_connected);
    args.optional_strings("semantic_query", input.semantic_query.as_deref());

    if !args.contains_key("query")
        && !args.contains_key("name_pattern")
        && !args.contains_key("qn_pattern")
        && !args.contains_key("semantic_query")
    {
        return Err("query, name_pattern, qn_pattern, or semantic_query is required".to_string());
    }

    Ok(args.finish())
}

fn text_args(project: &str, root: &Path, input: &TextInput) -> Result<Value, String> {
    let pattern = input.pattern.trim();
    if pattern.is_empty() {
        return Err("pattern is required".to_string());
    }
    let mode = TextSearchMode::parse_optional(input.mode.as_deref())?;

    let mut args = McpArgs::new(project);
    args.string("pattern", pattern);
    args.optional_bool("regex", input.regex);
    args.optional_string("mode", mode.map(TextSearchMode::as_str));
    args.optional_string("file_pattern", input.file_pattern.as_deref());
    args.optional_u64("context", input.context);
    args.optional_u64("limit", input.limit);

    if let Some(path_filter) = input
        .path_filter
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        args.string("path_filter", path_filter);
    } else if let Some(path) = input
        .path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        args.string("path_filter", anchored_path_filter(root, path));
    }

    Ok(args.finish())
}

fn trace_args(project: &str, input: &TraceInput) -> Result<Value, String> {
    let function_name = input.function_name.trim();
    if function_name.is_empty() {
        return Err("function_name is required".to_string());
    }
    let direction = TraceDirection::parse_optional(input.direction.as_deref())?;
    let mode = TraceMode::parse_optional(input.mode.as_deref())?;

    let mut args = McpArgs::new(project);
    args.string("function_name", function_name);
    args.optional_string("mode", mode.map(TraceMode::as_str));
    args.optional_string("direction", direction.map(TraceDirection::as_str));
    args.optional_u64("depth", input.depth);
    args.optional_string("parameter_name", input.parameter_name.as_deref());
    args.optional_bool("include_tests", input.include_tests);
    args.optional_bool("risk_labels", input.risk_labels);
    Ok(args.finish())
}

fn normalized_graph_relationship(relationship: Option<&str>) -> Option<String> {
    let relationship = relationship?.trim();
    (!relationship.is_empty()).then(|| relationship.to_ascii_uppercase())
}

fn open_args(project: &str, input: &OpenInput) -> Result<Value, String> {
    let qualified_name = input
        .qualified_name
        .as_deref()
        .map(str::trim)
        .filter(|qualified_name| !qualified_name.is_empty())
        .ok_or_else(|| open_handle_required_error(input.file_path.as_deref()))?;

    let mut args = McpArgs::new(project);
    args.string("qualified_name", qualified_name);
    args.optional_bool("include_neighbors", input.include_neighbors);
    Ok(args.finish())
}

fn open_handle_required_error(file_path: Option<&str>) -> String {
    if let Some(file_path) = file_path.map(str::trim).filter(|path| !path.is_empty()) {
        return format!(
            "qualified_name is required; got file_path={file_path}. Use Read for file paths or copy an exact `open:` handle from find_code/search_text."
        );
    }
    "qualified_name is required; copy an exact `open:` handle from find_code or search_text."
        .to_string()
}

fn codebase_contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn workspace_relative_path(root: &Path, path: &str) -> String {
    let candidate = Path::new(path);
    let relative = if candidate.is_absolute() {
        candidate.strip_prefix(root).unwrap_or(candidate)
    } else {
        candidate
    };
    relative
        .to_string_lossy()
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

fn anchored_path_filter(root: &Path, path: &str) -> String {
    let relative = workspace_relative_path(root, path);
    let escaped = escape_regex(&relative);
    if escaped.is_empty() {
        return "^".to_string();
    }
    let candidate = root.join(&relative);
    if candidate.is_file() || Path::new(&relative).extension().is_some() {
        format!("^{escaped}$")
    } else {
        format!("^{escaped}(/|$)")
    }
}

fn escape_regex(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '^' | '$' | '.' | '|' | '?' | '*' | '+' | '(' | ')' | '[' | ']' | '{' | '}'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

/// Builds the codebase-memory project name for a repository path.
#[must_use]
pub fn project_name_for_path(path: &Path) -> String {
    let path = absolute_display_path(path);
    let name = path
        .to_string_lossy()
        .trim_start_matches(&['/', '\\'][..])
        .replace(['/', '\\'], "-");

    if name.is_empty() {
        "root".to_string()
    } else {
        name
    }
}

fn absolute_display_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}

#[cfg(test)]
mod tests {
    use super::format::tool_result_from_output;
    use super::protocol::parse_last_json_line;
    use super::*;
    use crate::{
        RetrievalKind, RetrievalProfile, Tool, ToolDisplayKind, ToolOutputProfile, ToolResultState,
    };

    #[test]
    fn curated_tools_use_distinct_names_and_read_only_permissions() {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(FindCodeTool),
            Box::new(TraceSymbolTool),
            Box::new(OpenSymbolTool),
            Box::new(SearchTextTool),
        ];

        assert_eq!(tools[0].name(), tool_names::CODEBASE_FIND_CODE);
        assert_eq!(tools[1].name(), tool_names::CODEBASE_TRACE_SYMBOL);
        assert_eq!(tools[2].name(), tool_names::CODEBASE_OPEN_SYMBOL);
        assert_eq!(tools[3].name(), tool_names::CODEBASE_SEARCH_TEXT);
        assert!(
            tools
                .iter()
                .all(|tool| tool.permission_level() == PermissionLevel::ReadOnly)
        );
    }

    #[test]
    fn tool_schemas_express_mode_contract_constraints() {
        let graph_schema = FindCodeTool.input_schema();
        let graph_any_of = graph_schema["anyOf"]
            .as_array()
            .expect("graph search schema should expose alternatives");
        assert_eq!(graph_any_of.len(), 4);
        assert!(
            graph_any_of
                .iter()
                .any(|item| item["required"] == json!(["query"]))
        );
        assert!(
            graph_any_of
                .iter()
                .any(|item| item["required"] == json!(["semantic_query"]))
        );
        assert_eq!(graph_schema["properties"]["query"]["minLength"], 1);
        assert_eq!(graph_schema["properties"]["semantic_query"]["minItems"], 1);
        assert_eq!(
            graph_schema["properties"]["semantic_query"]["items"]["minLength"],
            1
        );

        let text_schema = SearchTextTool.input_schema();
        assert_eq!(text_schema["required"], json!(["pattern"]));
        assert!(text_schema.get("not").is_none());
        assert_eq!(text_schema["properties"]["pattern"]["minLength"], 1);

        let trace_description = TraceSymbolTool.description();
        assert!(trace_description.contains("exact qualified_name"));
        assert!(trace_description.contains("recovery name_pattern"));
    }

    #[test]
    fn graph_search_maps_directly_to_search_graph_arguments() {
        let args = graph_args(
            "home-alice-code-cersei",
            &GraphInput {
                query: Some("tool registry behavior".into()),
                name_pattern: None,
                qn_pattern: None,
                semantic_query: None,
                label: Some("Function".into()),
                file_pattern: Some("crates/cersei-tools/.*".into()),
                relationship: None,
                limit: Some(20),
                offset: Some(10),
                min_degree: None,
                max_degree: None,
                exclude_entry_points: Some(true),
                include_connected: None,
            },
        )
        .expect("graph args should build");

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["query"], "tool registry behavior");
        assert_eq!(args["label"], "Function");
        assert_eq!(args["file_pattern"], "crates/cersei-tools/.*");
        assert_eq!(args["limit"], 20);
        assert_eq!(args["offset"], 10);
        assert_eq!(args["exclude_entry_points"], true);
        assert!(args.get("pattern").is_none());
    }

    #[test]
    fn graph_search_normalizes_relationship_case() {
        let args = graph_args(
            "home-alice-code-cersei",
            &GraphInput {
                query: None,
                name_pattern: Some("ExportPage".into()),
                qn_pattern: None,
                semantic_query: None,
                label: None,
                file_pattern: None,
                relationship: Some(" calls ".into()),
                limit: None,
                offset: None,
                min_degree: None,
                max_degree: None,
                exclude_entry_points: None,
                include_connected: None,
            },
        )
        .expect("relationship should normalize");

        assert_eq!(args["relationship"], "CALLS");
    }

    #[test]
    fn graph_search_rejects_empty_semantic_query_after_trimming() {
        let error = graph_args(
            "home-alice-code-cersei",
            &GraphInput {
                query: None,
                name_pattern: None,
                qn_pattern: None,
                semantic_query: Some(vec!["  ".into()]),
                label: None,
                file_pattern: None,
                relationship: None,
                limit: None,
                offset: None,
                min_degree: None,
                max_degree: None,
                exclude_entry_points: None,
                include_connected: None,
            },
        )
        .expect_err("blank semantic query should be rejected");

        assert!(error.contains("semantic_query is required"));
    }

    #[test]
    fn text_search_maps_directly_to_search_code_arguments() {
        let args = text_args(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &TextInput {
                pattern: "streamTrainingProgress".into(),
                path: None,
                path_filter: Some("^studio/frontend/".into()),
                regex: Some(false),
                mode: Some("compact".into()),
                file_pattern: Some("*.ts".into()),
                context: Some(2),
                limit: Some(30),
            },
        )
        .expect("text args should build");

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["pattern"], "streamTrainingProgress");
        assert_eq!(args["path_filter"], "^studio/frontend/");
        assert_eq!(args["regex"], false);
        assert_eq!(args["mode"], "compact");
        assert_eq!(args["file_pattern"], "*.ts");
        assert_eq!(args["context"], 2);
        assert_eq!(args["limit"], 30);
        assert!(args.get("query").is_none());
    }

    #[test]
    fn text_search_normalizes_content_mode_to_compact() {
        let args = text_args(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &TextInput {
                pattern: "defaultSaveDirectory".into(),
                path: Some("studio/frontend/src/features/export/export-page.tsx".into()),
                path_filter: None,
                regex: None,
                mode: Some("content".into()),
                file_pattern: None,
                context: Some(2),
                limit: None,
            },
        )
        .expect("content mode should normalize");

        assert_eq!(args["mode"], "compact");
        assert_eq!(
            args["path_filter"],
            "^studio/frontend/src/features/export/export-page\\.tsx$"
        );
    }

    #[test]
    fn text_search_path_becomes_anchored_regex() {
        let root = Path::new("/home/alice/code/unsloth");
        let args = text_args(
            "home-alice-code-unsloth",
            root,
            &TextInput {
                pattern: "reconnect".into(),
                path: Some("studio/frontend/src/features/training".into()),
                path_filter: None,
                regex: None,
                mode: None,
                file_pattern: None,
                context: None,
                limit: None,
            },
        )
        .expect("text args should build");

        assert_eq!(
            args["path_filter"],
            "^studio/frontend/src/features/training(/|$)"
        );
    }

    #[test]
    fn text_search_absolute_file_path_becomes_exact_anchored_regex() {
        let root = Path::new("/home/alice/code/cersei");
        let args = text_args(
            "home-alice-code-cersei",
            root,
            &TextInput {
                pattern: "search_text".into(),
                path: Some(
                    "/home/alice/code/cersei/crates/cersei-tools/src/codebase_memory.rs".into(),
                ),
                path_filter: None,
                regex: None,
                mode: None,
                file_pattern: None,
                context: None,
                limit: None,
            },
        )
        .expect("text args should build");

        assert_eq!(
            args["path_filter"],
            "^crates/cersei-tools/src/codebase_memory\\.rs$"
        );
    }

    #[test]
    fn text_search_path_filter_passes_through_unchanged() {
        let args = text_args(
            "project",
            Path::new("/repo"),
            &TextInput {
                pattern: "error".into(),
                path: None,
                path_filter: Some("studio|frontend|training".into()),
                regex: None,
                mode: None,
                file_pattern: None,
                context: None,
                limit: None,
            },
        )
        .expect("text args should build");

        assert_eq!(args["path_filter"], "studio|frontend|training");
    }

    #[test]
    fn text_search_path_filter_wins_when_path_is_also_present() {
        let args = text_args(
            "project",
            Path::new("/repo"),
            &TextInput {
                pattern: "error".into(),
                path: Some("src".into()),
                path_filter: Some("^src/".into()),
                regex: None,
                mode: None,
                file_pattern: None,
                context: None,
                limit: None,
            },
        )
        .expect("mixed path filters should normalize");

        assert_eq!(args["path_filter"], "^src/");
    }

    #[test]
    fn project_name_matches_codebase_memory_path_slug() {
        assert_eq!(
            project_name_for_path(Path::new("/home/alice/code/cersei")),
            "home-alice-code-cersei"
        );
        assert_eq!(
            project_name_for_path(Path::new("/tmp/my.repo")),
            "tmp-my.repo"
        );
    }

    #[test]
    fn parses_last_json_line_after_logs() {
        let parsed = parse_last_json_line(
            "level=info msg=mem.init\n{\"project\":\"home-alice-code-cersei\",\"status\":\"ready\"}",
        )
        .expect("json line should parse");

        assert_eq!(parsed["status"], "ready");
    }

    #[test]
    fn formats_search_graph_response_for_models() {
        let output = serde_json::to_string(&json!({
            "total": 2,
            "search_mode": "bm25",
            "results": [{
                "name": "execute_exa_search",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.exa_search.execute_exa_search",
                "label": "Function",
                "file_path": "crates/cersei-tools/src/exa_search.rs",
                "start_line": 198,
                "end_line": 271,
                "rank": -24.4
            }],
            "has_more": true
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_FIND_CODE,
            SEARCH_GRAPH_TOOL,
            "home-alice-code-cersei",
            &json!({"query": "search provider"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(result.content.contains(
            "find_code results\nquery: \"search provider\"\nmode: bm25\ntotal: 2\nshown: 1"
        ));
        assert!(
            result
                .content
                .contains("1.\nname: execute_exa_search\nkind: Function\nfile: crates/cersei-tools/src/exa_search.rs:198-271")
        );
        assert!(result.content.contains(
            "read: Read file_path=\"crates/cersei-tools/src/exa_search.rs\" offset=197 limit=74"
        ));
        assert!(
            result.content.contains(
                "open: open_symbol qualified_name=\"home-alice-code-cersei.crates.cersei-tools.src.exa_search.execute_exa_search\""
            )
        );
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_graph_search");
        assert_eq!(metadata["mcp_tool"], SEARCH_GRAPH_TOOL);
        assert_eq!(metadata["shown"], 1);
        assert_eq!(metadata["zero_result"], false);
        assert_eq!(metadata["anchor_count"], 1);
        let presentation = result
            .presentation
            .as_ref()
            .expect("formatted result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::Normal);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                ..
            })
        ));
    }

    #[test]
    fn graph_search_no_matches_sets_presentation_state() {
        let output = serde_json::to_string(&json!({
            "total": 0,
            "search_mode": "bm25",
            "results": [],
            "has_more": false
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_FIND_CODE,
            SEARCH_GRAPH_TOOL,
            "home-alice-code-cersei",
            &json!({"query": "missing provider"}),
            &output,
        );

        assert!(!result.is_error);
        let presentation = result
            .presentation
            .as_ref()
            .expect("no-match result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::NoMatches);
        assert_eq!(
            presentation.summary.as_deref(),
            Some("query=\"missing provider\"")
        );
        assert_eq!(
            result
                .metadata
                .as_ref()
                .expect("metadata should be present")["zero_result"],
            true
        );
    }

    #[test]
    fn formats_semantic_search_graph_response_for_models() {
        let output = serde_json::to_string(&json!({
            "total": 1,
            "semantic_results": [{
                "name": "format_search_graph",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.codebase_memory.format.format_search_graph",
                "label": "Function",
                "file_path": "crates/cersei-tools/src/codebase_memory/format.rs",
                "start_line": 82,
                "end_line": 146
            }],
            "has_more": false
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_FIND_CODE,
            SEARCH_GRAPH_TOOL,
            "home-alice-code-cersei",
            &json!({"semantic_query": ["formatter anchors"]}),
            &output,
        );

        assert!(!result.is_error);
        assert!(
            result
                .content
                .contains("find_code results\nsemantic_query: [\"formatter anchors\"]\nmode: semantic\ntotal: 1\nshown: 1")
        );
        assert!(
            result
                .content
                .contains("open: open_symbol qualified_name=\"home-alice-code-cersei.")
        );
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                ..
            })
        ));
    }

    #[test]
    fn formats_search_code_response_for_models() {
        let output = serde_json::to_string(&json!({
            "results": [{
                "node": "search_request",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.codebase_memory.text_args",
                "label": "Function",
                "file": "crates/cersei-tools/src/codebase_memory.rs",
                "start_line": 846,
                "end_line": 879,
                "match_lines": [859]
            }],
            "raw_matches": [],
            "directories": {"crates/": 1},
            "total_grep_matches": 3,
            "total_results": 1,
            "raw_match_count": 0
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_SEARCH_TEXT,
            SEARCH_CODE_TOOL,
            "home-alice-code-cersei",
            &json!({
                "pattern": "anchored path filter",
                "path_filter": "^crates/cersei-tools/src/codebase_memory\\.rs$",
                "limit": 6,
                "mode": "compact",
                "regex": false
            }),
            &output,
        );

        assert!(!result.is_error);
        assert!(
            result
                .content
                .contains("search_text results\npattern: \"anchored path filter\"")
        );
        assert!(result.content.contains(
            "1.\nname: search_request\nkind: Function\nfile: crates/cersei-tools/src/codebase_memory.rs:846-879"
        ));
        assert!(result.content.contains(
            "read: Read file_path=\"crates/cersei-tools/src/codebase_memory.rs\" offset=858 limit=1"
        ));
        assert!(
            result
                .content
                .contains("open: open_symbol qualified_name=\"home-alice-code-cersei.")
        );
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_text_search");
        assert_eq!(metadata["mcp_tool"], SEARCH_CODE_TOOL);
        assert_eq!(metadata["total_grep_matches"], 3);
        assert_eq!(
            metadata["path_filter"],
            "^crates/cersei-tools/src/codebase_memory\\.rs$"
        );
        let presentation = result
            .presentation
            .as_ref()
            .expect("formatted result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::Normal);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Search,
                ..
            })
        ));
    }

    #[test]
    fn text_search_no_matches_sets_presentation_state() {
        let output = serde_json::to_string(&json!({
            "results": [],
            "raw_matches": [],
            "files": [],
            "total_grep_matches": 0,
            "total_results": 0,
            "raw_match_count": 0
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_SEARCH_TEXT,
            SEARCH_CODE_TOOL,
            "home-alice-code-cersei",
            &json!({
                "pattern": "missing symbol",
                "path_filter": "^crates/",
                "regex": false
            }),
            &output,
        );

        assert!(!result.is_error);
        let presentation = result
            .presentation
            .as_ref()
            .expect("no-match result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::NoMatches);
        assert_eq!(
            presentation.summary.as_deref(),
            Some("pattern=\"missing symbol\"; path_filter=\"^crates/\"")
        );
    }

    #[test]
    fn formats_code_snippet_as_source_block() {
        let output = serde_json::to_string(&json!({
            "name": "Widget",
            "qualified_name": "project.src.widget.Widget",
            "label": "Class",
            "file_path": "/repo/src/widget.rs",
            "start_line": 10,
            "end_line": 12,
            "source": "pub struct Widget;\n"
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_OPEN_SYMBOL,
            GET_CODE_SNIPPET_TOOL,
            "project",
            &json!({"qualified_name": "project.src.widget.Widget"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(
            result.content.contains(
                "Opened symbol\nname: Widget\nkind: Class\nfile: /repo/src/widget.rs:10-12"
            )
        );
        assert!(
            result
                .content
                .contains("read: Read file_path=\"/repo/src/widget.rs\" offset=9 limit=3")
        );
        assert!(
            result
                .content
                .contains("open: open_symbol qualified_name=\"project.src.widget.Widget\"")
        );
        assert!(
            result
                .content
                .contains("source:\n  10 | pub struct Widget;\n")
        );
        assert!(!result.content.contains("```"));
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Source,
                ..
            })
        ));
    }

    #[test]
    fn formats_trace_path_response_for_models() {
        let output = serde_json::to_string(&json!({
            "function": "build_agent",
            "direction": "both",
            "mode": "calls",
            "callers": [{
                "name": "main",
                "qualified_name": "project.src.main",
                "hop": 1
            }],
            "callees": []
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_TRACE_SYMBOL,
            TRACE_PATH_TOOL,
            "project",
            &json!({"function_name": "build_agent"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(
            result.content.contains(
                "trace_symbol trace\nfunction: build_agent\nmode: calls\ndirection: both"
            )
        );
        assert!(result.content.contains("Callers:\n1.\nname: main\nhop: 1"));
        assert!(
            result
                .content
                .contains("open: open_symbol qualified_name=\"project.src.main\"")
        );
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_trace");
        assert_eq!(metadata["mcp_tool"], TRACE_PATH_TOOL);
        assert_eq!(metadata["anchor_count"], 1);
        let presentation = result
            .presentation
            .as_ref()
            .expect("formatted result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::Normal);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::Retrieval(RetrievalProfile {
                kind: RetrievalKind::Trace,
                ..
            })
        ));
    }

    #[test]
    fn trace_no_matches_sets_presentation_state() {
        let output = serde_json::to_string(&json!({
            "function": "project.src.missing",
            "direction": "both",
            "mode": "calls",
            "callers": [],
            "callees": []
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_TRACE_SYMBOL,
            TRACE_PATH_TOOL,
            "project",
            &json!({"function_name": "project.src.missing"}),
            &output,
        );

        assert!(!result.is_error);
        let presentation = result
            .presentation
            .as_ref()
            .expect("no-match result should carry presentation metadata");
        assert_eq!(presentation.display_kind, ToolDisplayKind::Codebase);
        assert_eq!(presentation.result_state, ToolResultState::NoMatches);
        assert_eq!(presentation.summary.as_deref(), Some("project.src.missing"));
    }

    #[test]
    fn formats_codebase_error_as_tool_error() {
        let output = serde_json::to_string(&json!({
            "error": "function not found",
            "hint": "Use search_graph first."
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_TRACE_SYMBOL,
            TRACE_PATH_TOOL,
            "project",
            &json!({"function_name": "missing"}),
            &output,
        );

        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("Codebase tool failed: function not found")
        );
        assert!(result.content.contains("Hint: Use search_graph first."));
        assert!(result.content.contains("Recovery: run find_code"));
        assert!(result.content.contains("name_pattern=\".*missing.*\""));
        assert_eq!(
            result
                .metadata
                .as_ref()
                .expect("metadata should be present")["format"],
            "error"
        );
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["recovery_tool"], tool_names::CODEBASE_FIND_CODE);
        assert_eq!(metadata["recovery_name_pattern"], ".*missing.*");
    }

    #[test]
    fn codebase_open_errors_explain_exact_handle_usage() {
        let output = serde_json::to_string(&json!({
            "error": "symbol not found"
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            tool_names::CODEBASE_OPEN_SYMBOL,
            GET_CODE_SNIPPET_TOOL,
            "project",
            &json!({"qualified_name": "project.src.made_up"}),
            &output,
        );

        assert!(result.is_error);
        assert!(result.content.contains("copy an exact `open:` handle"));
        assert!(result.content.contains("Do not construct qualified names"));
    }

    #[test]
    fn raw_output_falls_back_when_unparsed() {
        let result = tool_result_from_output(
            tool_names::CODEBASE_FIND_CODE,
            SEARCH_GRAPH_TOOL,
            "project",
            &json!({"query": "provider"}),
            "not json",
        );

        assert!(!result.is_error);
        assert_eq!(result.content, "not json");
        assert_eq!(
            result.metadata.expect("metadata should be present")["format"],
            "raw"
        );
    }

    #[test]
    fn trace_maps_to_trace_path_arguments() {
        let args = trace_args(
            "home-alice-code-cersei",
            &TraceInput {
                function_name: "build_agent".into(),
                mode: Some("calls".into()),
                direction: Some("outbound".into()),
                depth: Some(4),
                parameter_name: None,
                include_tests: Some(false),
                risk_labels: Some(true),
            },
        )
        .expect("trace args should build");

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["function_name"], "build_agent");
        assert_eq!(args["mode"], "calls");
        assert_eq!(args["direction"], "outbound");
        assert_eq!(args["depth"], 4);
        assert_eq!(args["include_tests"], false);
        assert_eq!(args["risk_labels"], true);
    }

    #[test]
    fn trace_normalizes_direction_case_and_aliases() {
        for (input, expected) in [
            (" OUTBOUND ", "outbound"),
            ("INBOUND", "inbound"),
            ("callers", "inbound"),
            ("callees", "outbound"),
        ] {
            let args = trace_args(
                "home-alice-code-cersei",
                &TraceInput {
                    function_name: "exportGGUF".into(),
                    mode: Some("calls".into()),
                    direction: Some(input.into()),
                    depth: None,
                    parameter_name: None,
                    include_tests: None,
                    risk_labels: None,
                },
            )
            .expect("direction should normalize");

            assert_eq!(args["direction"], expected);
        }
    }

    #[test]
    fn open_maps_to_get_code_snippet_arguments() {
        let args = open_args(
            "home-alice-code-cersei",
            &OpenInput {
                qualified_name: Some(
                    "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent".into(),
                ),
                file_path: None,
                include_neighbors: Some(true),
            },
        )
        .expect("open args should build");

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(
            args["qualified_name"],
            "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent"
        );
        assert_eq!(args["include_neighbors"], true);
    }

    #[test]
    fn open_rejects_file_path_with_actionable_error() {
        let error = open_args(
            "home-alice-code-cersei",
            &OpenInput {
                qualified_name: None,
                file_path: Some("studio/frontend/src/features/export/export-page.tsx".into()),
                include_neighbors: None,
            },
        )
        .expect_err("file path is not an open handle");

        assert!(
            error.contains("got file_path=studio/frontend/src/features/export/export-page.tsx")
        );
        assert!(error.contains("Use Read for file paths"));
        assert!(error.contains("open:"));
    }
}
