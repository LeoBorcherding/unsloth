//! Curated codebase-memory tools.

use crate::tool_primitives::git;
use crate::{
    CodebaseRetrievalKind, CodebaseRetrievalProfile, PermissionLevel, RetrievalAnchor, Tool,
    ToolCategory, ToolContext, ToolOutputProfile, ToolResult, tool_names,
};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const DEFAULT_SEARCH_LIMIT: u64 = 10;
const MAX_SEARCH_LIMIT: u64 = 15;
const DEFAULT_TRACE_DEPTH: u64 = 3;
const SEARCH_GRAPH_TOOL: &str = "search_graph";
const TRACE_PATH_TOOL: &str = "trace_path";
const GET_CODE_SNIPPET_TOOL: &str = "get_code_snippet";

/// Searches indexed code symbols and text.
pub struct CodebaseSearchTool;

/// Traces callers, callees, and related code paths.
pub struct CodebaseTraceTool;

/// Opens indexed source for a symbol.
pub struct CodebaseOpenTool;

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

    async fn call(&self, tool_name: &str, args: Value) -> ToolResult {
        let Some(manager) = &self.ctx.mcp_manager else {
            return ToolResult::error(
                "Codebase Mode is enabled, but the codebase sidecar is not connected",
            );
        };

        match manager.call_tool(tool_name, Some(args.clone())).await {
            Ok(output) => tool_result_from_output(tool_name, &self.project, &args, &output),
            Err(error) => ToolResult::error(codebase_tool_error(tool_name, &error)),
        }
    }
}

struct FormattedOutput {
    content: String,
    metadata: Value,
    profile: Option<ToolOutputProfile>,
}

#[derive(Debug, Deserialize)]
struct SearchInput {
    query: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct TraceInput {
    name: String,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    depth: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct OpenInput {
    name: String,
    #[serde(default)]
    include_neighbors: Option<bool>,
}

#[async_trait]
impl Tool for CodebaseSearchTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_SEARCH
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Search indexed code symbols and concepts with the codebase graph. Use Grep/Glob for exact literals, config text, punctuation-heavy patterns, and path searches."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language concept or symbol name to search in the indexed graph"
                },
                "path": {
                    "type": "string",
                    "description": "Optional workspace-relative file/folder path or glob for symbol-name searches only"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 15,
                    "description": "Maximum number of results, clamped to 15"
                }
            },
            "required": ["query"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: SearchInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.query.trim().is_empty() {
            return ToolResult::error("query is required");
        }
        let requested_limit = input.limit;

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let request = match search_request(&client.project, &client.root, &input) {
            Ok(request) => request,
            Err(error) => return ToolResult::error(error),
        };

        let mut result = client.call(SEARCH_GRAPH_TOOL, request.clone()).await;
        add_search_limit_metadata(&mut result, requested_limit);
        result
    }
}

#[async_trait]
impl Tool for CodebaseTraceTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_TRACE
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Trace callers and callees for a known function or symbol. Use after search/open identifies the target."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Function, method, or symbol name to trace"
                },
                "direction": {
                    "type": "string",
                    "enum": ["inbound", "outbound", "both"],
                    "description": "Trace callers, callees, or both"
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Maximum trace depth"
                }
            },
            "required": ["name"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: TraceInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.name.trim().is_empty() {
            return ToolResult::error("name is required");
        }

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let direction = input.direction.unwrap_or_else(|| "both".to_string());
        if !matches!(direction.as_str(), "inbound" | "outbound" | "both") {
            return ToolResult::error("direction must be inbound, outbound, or both");
        }

        let args = trace_args(&client.project, &input.name, &direction, input.depth);

        client.call(TRACE_PATH_TOOL, args).await
    }
}

#[async_trait]
impl Tool for CodebaseOpenTool {
    fn name(&self) -> &str {
        tool_names::CODEBASE_OPEN
    }

    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Tool trait requires borrowed string descriptions"
    )]
    fn description(&self) -> &str {
        "Open indexed source using an `open:` handle from CodebaseSearch. Use Read only before editing or for broader exact file context."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Value from a CodebaseSearch `open:` line"
                },
                "include_neighbors": {
                    "type": "boolean",
                    "description": "Include nearby graph context"
                }
            },
            "required": ["name"]
        })
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Mcp
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: OpenInput = match serde_json::from_value(input) {
            Ok(input) => input,
            Err(error) => return ToolResult::error(format!("Invalid input: {error}")),
        };
        if input.name.trim().is_empty() {
            return ToolResult::error("name is required");
        }

        let client = match CodebaseMemoryClient::for_context(ctx).await {
            Ok(client) => client,
            Err(error) => return ToolResult::error(error),
        };
        let args = open_args(&client.project, &input.name, input.include_neighbors);

        client.call(GET_CODE_SNIPPET_TOOL, args).await
    }
}

fn tool_result_from_output(
    tool_name: &str,
    project: &str,
    args: &Value,
    output: &str,
) -> ToolResult {
    let mut metadata = json!({
        "source": "codebase_memory",
        "mcp_tool": tool_name,
        "project": project,
        "arguments": args,
    });

    let Some(parsed) = parse_last_json_line(output) else {
        set_metadata_field(&mut metadata, "format", json!("raw"));
        return ToolResult::success(output).with_metadata(metadata);
    };

    if let Some(message) = codebase_error_message(tool_name, &parsed) {
        set_metadata_field(&mut metadata, "format", json!("error"));
        return ToolResult::error(message).with_metadata(metadata);
    }

    if let Some(formatted) = format_codebase_output(tool_name, &parsed, args) {
        metadata = with_metadata_fields(metadata, &formatted.metadata);
        let mut result = ToolResult::success(formatted.content).with_metadata(metadata);
        if let Some(profile) = formatted.profile {
            result = result.with_output_profile(profile);
        }
        result
    } else {
        set_metadata_field(&mut metadata, "format", json!("raw_json"));
        ToolResult::success(output).with_metadata(metadata)
    }
}

/// Parses the final JSON line from codebase-memory output.
#[must_use]
pub fn parse_last_json_line(output: &str) -> Option<Value> {
    output
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line.trim()).ok())
}

fn codebase_tool_error(tool_name: &str, error: impl std::fmt::Display) -> String {
    let mut message = format!("Codebase tool failed: {error}");
    append_codebase_open_hint(tool_name, &mut message);
    message
}

fn codebase_error_message(tool_name: &str, value: &Value) -> Option<String> {
    let error = value.get("error").and_then(Value::as_str)?;
    let mut message = format!("Codebase tool failed: {error}");
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        message.push_str("\nHint: ");
        message.push_str(hint);
    }
    append_codebase_open_hint(tool_name, &mut message);
    Some(message)
}

fn append_codebase_open_hint(tool_name: &str, message: &mut String) {
    if tool_name == GET_CODE_SNIPPET_TOOL {
        message.push_str(
            "\nHint: copy an exact `open:` handle from CodebaseSearch. \
Do not construct qualified names. Use Read for file/module paths.",
        );
    }
}

fn format_codebase_output(tool_name: &str, value: &Value, args: &Value) -> Option<FormattedOutput> {
    match tool_name {
        SEARCH_GRAPH_TOOL => format_search_graph(value, args),
        TRACE_PATH_TOOL => format_trace_path(value),
        GET_CODE_SNIPPET_TOOL => format_code_snippet(value),
        _ => None,
    }
}

fn format_search_graph(value: &Value, args: &Value) -> Option<FormattedOutput> {
    let results = value.get("results").and_then(Value::as_array)?;
    let total = value
        .get("total")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64::try_from(results.len()).unwrap_or(u64::MAX));
    let mode = value
        .get("search_mode")
        .and_then(Value::as_str)
        .unwrap_or("search");
    let has_more = value
        .get("has_more")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let subject = search_subject(args);
    let mut lines = vec![format!(
        "CodebaseSearch: {subject}{total} total {mode} results; showing {}.",
        results.len()
    )];

    if results.is_empty() {
        lines.push(
            "No indexed symbols matched; narrow the query, open/read a related anchor, or use Grep/Glob for exact literals and paths."
                .into(),
        );
    }

    for (index, result) in results.iter().enumerate() {
        lines.push(format_search_result_line(index + 1, result));
    }

    if has_more {
        lines.push(
            "More results available; read/open a returned result or narrow the query.".into(),
        );
    }

    Some(FormattedOutput {
        content: lines.join("\n"),
        metadata: json!({
            "format": "codebase_search",
            "total": total,
            "shown": results.len(),
            "has_more": has_more,
            "search_mode": mode,
        }),
        profile: Some(ToolOutputProfile::CodebaseRetrieval(
            CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Search,
                subject: search_subject_label(args),
                total: Some(total),
                shown: Some(u64::try_from(results.len()).unwrap_or(u64::MAX)),
                anchors: results
                    .iter()
                    .map(search_anchor_from_node)
                    .collect::<Vec<_>>(),
            },
        )),
    })
}

fn format_code_snippet(value: &Value) -> Option<FormattedOutput> {
    let source = value.get("source").and_then(Value::as_str)?;
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| value.get("qualified_name").and_then(Value::as_str))
        .unwrap_or("<unknown>");
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    let file_path = value
        .get("file_path")
        .and_then(Value::as_str)
        .unwrap_or("<unknown file>");
    let qualified_name = value.get("qualified_name").and_then(Value::as_str);
    let span = node_file_span(value);
    let fence = code_fence_for(source);
    let language = language_for_path(file_path);

    let mut content = format!("CodebaseOpen: {name} [{label}] {span}\n");
    if let Some(read_hint) = read_hint_from_node(value) {
        content.push_str("read: ");
        content.push_str(&read_hint);
        content.push('\n');
    }
    if let Some(qualified_name) = qualified_name {
        content.push_str("open: ");
        content.push_str(qualified_name);
        content.push('\n');
    }
    content.push('\n');
    content.push_str(fence);
    content.push_str(language);
    content.push('\n');
    content.push_str(source);
    if !source.ends_with('\n') {
        content.push('\n');
    }
    content.push_str(fence);

    Some(FormattedOutput {
        content,
        metadata: json!({
            "format": "codebase_open",
            "name": name,
            "qualified_name": qualified_name,
            "label": label,
            "file_path": file_path,
            "start_line": value.get("start_line").and_then(Value::as_u64),
            "end_line": value.get("end_line").and_then(Value::as_u64),
        }),
        profile: Some(ToolOutputProfile::CodebaseRetrieval(
            CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Open,
                subject: qualified_name.unwrap_or(name).to_string(),
                total: Some(1),
                shown: Some(1),
                anchors: vec![anchor_from_node(value, name, label, &span)],
            },
        )),
    })
}

fn format_trace_path(value: &Value) -> Option<FormattedOutput> {
    let inbound_nodes = value
        .get("callers")
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    let outbound_nodes = value
        .get("callees")
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    if inbound_nodes.is_none() && outbound_nodes.is_none() {
        return None;
    }

    let function = value
        .get("function")
        .and_then(Value::as_str)
        .or_else(|| value.get("function_name").and_then(Value::as_str))
        .unwrap_or("<unknown>");
    let direction = value
        .get("direction")
        .and_then(Value::as_str)
        .unwrap_or("both");
    let mode = value.get("mode").and_then(Value::as_str).unwrap_or("calls");
    let inbound_count = inbound_nodes.map_or(0, <[Value]>::len);
    let outbound_count = outbound_nodes.map_or(0, <[Value]>::len);

    let mut lines = vec![format!("CodebaseTrace: {function} ({mode}, {direction}).")];
    append_trace_section(&mut lines, "Callers", "No callers found.", inbound_nodes);
    append_trace_section(&mut lines, "Callees", "No callees found.", outbound_nodes);

    Some(FormattedOutput {
        content: lines.join("\n"),
        metadata: json!({
            "format": "codebase_trace",
            "function": function,
            "direction": direction,
            "mode": mode,
            "callers": inbound_count,
            "callees": outbound_count,
        }),
        profile: Some(ToolOutputProfile::CodebaseRetrieval(
            CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Trace,
                subject: function.to_string(),
                total: Some(u64::try_from(inbound_count + outbound_count).unwrap_or(u64::MAX)),
                shown: Some(u64::try_from(inbound_count + outbound_count).unwrap_or(u64::MAX)),
                anchors: trace_anchors(inbound_nodes, outbound_nodes),
            },
        )),
    })
}

fn append_trace_section(
    lines: &mut Vec<String>,
    heading: &str,
    empty_message: &str,
    nodes: Option<&[Value]>,
) {
    lines.push(format!("{heading}:"));
    let Some(nodes) = nodes else {
        lines.push(empty_message.into());
        return;
    };
    if nodes.is_empty() {
        lines.push(empty_message.into());
        return;
    }

    for (index, node) in nodes.iter().enumerate() {
        let name = node
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("<unknown>");
        let hop = node.get("hop").and_then(Value::as_u64);
        match hop {
            Some(hop) => lines.push(format!("{}. {name} (hop {hop})", index + 1)),
            None => lines.push(format!("{}. {name}", index + 1)),
        }

        let mut anchors = Vec::new();
        if let Some(read_hint) = read_hint_from_node(node) {
            anchors.push(format!("read: {read_hint}"));
        }
        if let Some(qualified_name) = node.get("qualified_name").and_then(Value::as_str) {
            anchors.push(format!("open: {qualified_name}"));
        }
        if !anchors.is_empty() {
            lines.push(format!("   {}", anchors.join("; ")));
        }
    }
}

fn format_search_result_line(index: usize, value: &Value) -> String {
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    format_result_line(index, name, label, &node_file_span(value), value)
}

fn search_anchor_from_node(value: &Value) -> RetrievalAnchor {
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    anchor_from_node(value, name, label, &node_file_span(value))
}

fn format_result_line(index: usize, name: &str, label: &str, span: &str, value: &Value) -> String {
    let mut line = format!("{index}. {name} [{label}] {span}");
    if let Some(read_hint) = read_hint_from_node(value) {
        line.push_str("; read: ");
        line.push_str(&read_hint);
    }
    if let Some(qualified_name) = value.get("qualified_name").and_then(Value::as_str) {
        line.push_str("; open: ");
        line.push_str(qualified_name);
    }
    line
}

fn anchor_from_node(value: &Value, name: &str, label: &str, span: &str) -> RetrievalAnchor {
    let read_path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let matched_line = first_match_line(value);
    let start_line = matched_line.or_else(|| value.get("start_line").and_then(Value::as_u64));
    let end_line = matched_line
        .is_none()
        .then(|| value.get("end_line").and_then(Value::as_u64))
        .flatten();

    RetrievalAnchor {
        label: Some(format!("{name} [{label}] {span}")),
        read_path,
        start_line,
        end_line,
        open_handle: value
            .get("qualified_name")
            .and_then(Value::as_str)
            .map(ToString::to_string),
    }
}

fn trace_anchors(
    inbound_nodes: Option<&[Value]>,
    outbound_nodes: Option<&[Value]>,
) -> Vec<RetrievalAnchor> {
    inbound_nodes
        .into_iter()
        .chain(outbound_nodes)
        .flatten()
        .map(|node| {
            let name = node
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unknown>");
            let label = node
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("Symbol");
            anchor_from_node(node, name, label, &node_file_span(node))
        })
        .collect()
}

fn search_subject(args: &Value) -> String {
    let subject = search_subject_label(args);
    if subject.is_empty() {
        String::new()
    } else {
        format!("{subject}; ")
    }
}

fn search_subject_label(args: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(query) = args.get("query").and_then(Value::as_str) {
        parts.push(format!("query=\"{}\"", compact_summary_value(query)));
    }
    if let Some(pattern) = args.get("name_pattern").and_then(Value::as_str) {
        parts.push(format!(
            "name_pattern=\"{}\"",
            compact_summary_value(pattern)
        ));
    }
    if let Some(pattern) = args.get("pattern").and_then(Value::as_str) {
        parts.push(format!("pattern=\"{}\"", compact_summary_value(pattern)));
    }
    if let Some(path) = args.get("file_pattern").and_then(Value::as_str) {
        parts.push(format!("path=\"{}\"", compact_summary_value(path)));
    } else if let Some(path) = args.get("path_filter").and_then(Value::as_str) {
        parts.push(format!("path_filter=\"{}\"", compact_summary_value(path)));
    }

    if parts.is_empty() {
        String::new()
    } else {
        parts.join("; ")
    }
}

fn compact_summary_value(value: &str) -> String {
    const MAX_SUMMARY_CHARS: usize = 120;
    let mut summary = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if summary.len() > MAX_SUMMARY_CHARS {
        let end = char_boundary_at_or_before(&summary, MAX_SUMMARY_CHARS);
        summary.truncate(end);
        summary.push_str("...");
    }
    summary
}

fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn node_file_span(value: &Value) -> String {
    let file_path = value
        .get("file_path")
        .or_else(|| value.get("file"))
        .and_then(Value::as_str)
        .unwrap_or("<unknown file>");
    format_file_span(
        file_path,
        value.get("start_line").and_then(Value::as_u64),
        value.get("end_line").and_then(Value::as_u64),
    )
}

fn read_hint_from_node(value: &Value) -> Option<String> {
    let file_path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)?;
    let line = first_match_line(value).or_else(|| value.get("start_line").and_then(Value::as_u64));
    Some(match line {
        Some(line) => format!("{file_path}:{line}"),
        None => file_path.to_string(),
    })
}

fn first_match_line(value: &Value) -> Option<u64> {
    value
        .get("match_lines")
        .and_then(Value::as_array)
        .and_then(|lines| lines.first())
        .and_then(Value::as_u64)
}

fn format_file_span(file_path: &str, start_line: Option<u64>, end_line: Option<u64>) -> String {
    match (start_line, end_line) {
        (Some(start), Some(end)) if start != end => format!("{file_path}:{start}-{end}"),
        (Some(line), _) | (_, Some(line)) => format!("{file_path}:{line}"),
        (None, None) => file_path.to_string(),
    }
}

fn code_fence_for(source: &str) -> &'static str {
    if source.contains("```") {
        "````"
    } else {
        "```"
    }
}

fn language_for_path(file_path: &str) -> &'static str {
    match Path::new(file_path)
        .extension()
        .and_then(|ext| ext.to_str())
    {
        Some("rs") => "rust",
        Some("toml") => "toml",
        Some("json") => "json",
        Some("md") => "markdown",
        Some("ts") => "typescript",
        Some("tsx") => "tsx",
        Some("js") => "javascript",
        Some("jsx") => "jsx",
        Some("py") => "python",
        Some("go") => "go",
        Some("java") => "java",
        Some("kt") => "kotlin",
        Some("c" | "h") => "c",
        Some("cc" | "cpp" | "cxx" | "hpp") => "cpp",
        Some("cs") => "csharp",
        Some("php") => "php",
        Some("rb") => "ruby",
        Some("swift") => "swift",
        Some("sh" | "bash" | "zsh" | "fish") => "bash",
        Some("yaml" | "yml") => "yaml",
        Some("html") => "html",
        Some("css") => "css",
        Some("scss") => "scss",
        Some("sql") => "sql",
        _ => "",
    }
}

fn with_metadata_fields(mut metadata: Value, fields: &Value) -> Value {
    if let (Some(metadata), Some(fields)) = (metadata.as_object_mut(), fields.as_object()) {
        for (key, value) in fields {
            metadata.insert(key.clone(), value.clone());
        }
    }
    metadata
}

fn set_metadata_field(metadata: &mut Value, key: &str, value: Value) {
    if let Some(metadata) = metadata.as_object_mut() {
        metadata.insert(key.to_string(), value);
    }
}

fn add_search_limit_metadata(result: &mut ToolResult, requested_limit: Option<u64>) {
    let effective_limit = clamped_search_limit(requested_limit);
    let metadata = result.metadata.get_or_insert_with(|| json!({}));
    set_metadata_field(
        metadata,
        "requested_limit",
        requested_limit.map_or(Value::Null, Value::from),
    );
    set_metadata_field(metadata, "effective_limit", Value::from(effective_limit));
    set_metadata_field(
        metadata,
        "limit_clamped",
        Value::from(requested_limit.is_some_and(|limit| limit != effective_limit)),
    );
}

fn search_request(project: &str, root: &Path, input: &SearchInput) -> Result<Value, String> {
    let query = input.query.trim().to_string();
    let path = input
        .path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(|path| workspace_relative_path(root, path));
    let limit = clamped_search_limit(input.limit);

    if let Some(path) = path.as_deref() {
        if !is_single_symbol_query(&query) {
            return Err(
                "CodebaseSearch path filters only apply to symbol-name searches. \
For natural language discovery, search without `path`; for exact text, config, errors, \
or path-scoped content, use Grep/Glob or Read."
                    .to_string(),
            );
        }

        return Ok(search_graph_args(project, &query, Some(path), limit));
    }

    if is_exact_text_query(&query) {
        return Err(
            "CodebaseSearch is for indexed symbols and concepts. Use Grep for exact literals, \
constants, error text, punctuation-heavy patterns, or path searches; use Glob for file discovery; \
use Read when the file is already known."
                .to_string(),
        );
    }

    Ok(search_graph_args(project, &query, None, limit))
}

fn search_graph_args(project: &str, query: &str, path: Option<&str>, limit: u64) -> Value {
    let mut args = if is_single_symbol_query(query) {
        json!({
            "project": project,
            "name_pattern": contains_regex(query),
            "limit": limit,
        })
    } else {
        json!({
            "project": project,
            "query": query,
            "limit": limit,
        })
    };

    if let Some(path) = path {
        args["file_pattern"] = Value::String(path.to_string());
    }

    args
}

fn clamped_search_limit(limit: Option<u64>) -> u64 {
    limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(1, MAX_SEARCH_LIMIT)
}

fn is_exact_text_query(query: &str) -> bool {
    let trimmed = query.trim();
    is_constant_like(trimmed) || contains_code_punctuation(trimmed) || is_path_like_query(trimmed)
}

fn is_single_symbol_query(query: &str) -> bool {
    !query.is_empty()
        && !query.chars().any(char::is_whitespace)
        && query
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn is_constant_like(query: &str) -> bool {
    query.contains('_')
        && query
            .chars()
            .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_')
}

fn contains_code_punctuation(query: &str) -> bool {
    query.chars().any(|ch| {
        matches!(
            ch,
            '"' | '\'' | '`' | '=' | ';' | '{' | '}' | '(' | ')' | '[' | ']'
        )
    }) || query.contains("::")
        || query.contains("->")
        || query.contains("=>")
}

fn is_path_like_query(query: &str) -> bool {
    !query.chars().any(char::is_whitespace)
        && (query.contains('/') || query.contains('\\') || Path::new(query).extension().is_some())
}

fn contains_regex(literal: &str) -> String {
    format!(".*{}.*", escape_regex(literal))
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
        .to_string()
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

fn trace_args(project: &str, name: &str, direction: &str, depth: Option<u64>) -> Value {
    json!({
        "project": project,
        "function_name": name,
        "mode": "calls",
        "direction": direction,
        "depth": depth.unwrap_or(DEFAULT_TRACE_DEPTH),
    })
}

fn open_args(project: &str, name: &str, include_neighbors: Option<bool>) -> Value {
    json!({
        "project": project,
        "qualified_name": name,
        "include_neighbors": include_neighbors.unwrap_or(false),
    })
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
    use super::*;
    use crate::Tool;

    #[test]
    fn curated_tools_use_distinct_names_and_read_only_permissions() {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(CodebaseSearchTool),
            Box::new(CodebaseTraceTool),
            Box::new(CodebaseOpenTool),
        ];

        assert_eq!(tools[0].name(), tool_names::CODEBASE_SEARCH);
        assert_eq!(tools[1].name(), tool_names::CODEBASE_TRACE);
        assert_eq!(tools[2].name(), tool_names::CODEBASE_OPEN);
        assert!(
            tools
                .iter()
                .all(|tool| tool.permission_level() == PermissionLevel::ReadOnly)
        );
    }

    #[test]
    fn curated_tool_schemas_are_compact() {
        let search_schema = CodebaseSearchTool.input_schema();
        let trace_schema = CodebaseTraceTool.input_schema();
        let open_schema = CodebaseOpenTool.input_schema();

        assert!(search_schema["properties"]["query"].is_object());
        assert!(search_schema["properties"]["limit"].is_object());
        assert!(trace_schema["properties"]["name"].is_object());
        assert!(trace_schema["properties"]["depth"].is_object());
        assert!(open_schema["properties"]["name"].is_object());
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
            SEARCH_GRAPH_TOOL,
            "home-alice-code-cersei",
            &json!({"query": "search provider"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(result.content.contains(
            "CodebaseSearch: query=\"search provider\"; 2 total bm25 results; showing 1."
        ));
        assert!(
            result
                .content
                .contains("1. execute_exa_search [Function] crates/cersei-tools/src/exa_search.rs:198-271; read: crates/cersei-tools/src/exa_search.rs:198; open: home-alice-code-cersei.")
        );
        assert!(
            result.content.contains(
                "More results available; read/open a returned result or narrow the query."
            )
        );
        assert!(!result.content.contains("qn:"));
        assert!(!result.content.contains("\"qualified_name\""));
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_search");
        assert_eq!(metadata["shown"], 1);
        assert!(metadata.get("raw_response").is_none());
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::CodebaseRetrieval(CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Search,
                ..
            })
        ));
    }

    #[test]
    fn formats_broad_search_results_with_exact_open_handle() {
        let output = serde_json::to_string(&json!({
            "total": 1,
            "results": [{
                "name": "crates/cersei-tools/src/lib.rs",
                "qualified_name": "home-alice-code-cersei.crates.cersei-tools.src.lib",
                "label": "Module",
                "file_path": "crates/cersei-tools/src/lib.rs",
                "start_line": 1,
                "end_line": 610
            }],
            "has_more": false
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
            SEARCH_GRAPH_TOOL,
            "project",
            &json!({"query": "lib"}),
            &output,
        );

        assert!(
            result
                .content
                .contains("open: home-alice-code-cersei.crates.cersei-tools.src.lib")
        );
        assert!(!result.content.contains("open with"));
    }

    #[test]
    fn exact_text_queries_get_normal_tool_guidance() {
        let error = search_request(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "WEB_SEARCH".into(),
                path: None,
                limit: Some(7),
            },
        )
        .expect_err("constants should use exact text tools");

        assert!(error.contains("Use Grep for exact literals"));
        assert!(error.contains("use Glob for file discovery"));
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
            GET_CODE_SNIPPET_TOOL,
            "project",
            &json!({"qualified_name": "project.src.widget.Widget"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(result.content.contains("CodebaseOpen: Widget [Class]"));
        assert!(
            result
                .content
                .contains("CodebaseOpen: Widget [Class] /repo/src/widget.rs:10-12")
        );
        assert!(result.content.contains("read: /repo/src/widget.rs:10"));
        assert!(result.content.contains("open: project.src.widget.Widget"));
        assert!(result.content.contains("```rust\npub struct Widget;\n```"));
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_open");
        assert_eq!(metadata["file_path"], "/repo/src/widget.rs");
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::CodebaseRetrieval(CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Open,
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
            TRACE_PATH_TOOL,
            "project",
            &json!({"function_name": "build_agent"}),
            &output,
        );

        assert!(!result.is_error);
        assert!(
            result
                .content
                .contains("CodebaseTrace: build_agent (calls, both).")
        );
        assert!(result.content.contains("Callers:\n1. main (hop 1)"));
        assert!(result.content.contains("open: project.src.main"));
        assert!(result.content.contains("Callees:\nNo callees found."));
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["format"], "codebase_trace");
        assert_eq!(metadata["callers"], 1);
        assert_eq!(metadata["callees"], 0);
        assert!(matches!(
            result.output_profile,
            ToolOutputProfile::CodebaseRetrieval(CodebaseRetrievalProfile {
                kind: CodebaseRetrievalKind::Trace,
                ..
            })
        ));
    }

    #[test]
    fn formats_codebase_error_as_tool_error() {
        let output = serde_json::to_string(&json!({
            "error": "function not found",
            "hint": "Use search_graph first."
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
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
        assert_eq!(
            result.metadata.expect("metadata should be present")["format"],
            "error"
        );
    }

    #[test]
    fn codebase_open_errors_explain_exact_handle_usage() {
        let output = serde_json::to_string(&json!({
            "error": "symbol not found"
        }))
        .expect("fixture should serialize");

        let result = tool_result_from_output(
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
    fn search_limit_metadata_records_requested_and_effective_values() {
        let mut result = ToolResult::success("ok").with_metadata(json!({}));

        add_search_limit_metadata(&mut result, Some(30));

        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["requested_limit"], 30);
        assert_eq!(metadata["effective_limit"], MAX_SEARCH_LIMIT);
        assert_eq!(metadata["limit_clamped"], true);
    }

    fn search_call(project: &str, root: &Path, input: &SearchInput) -> Value {
        search_request(project, root, input).expect("search request should be valid")
    }

    #[test]
    fn natural_search_maps_to_search_graph_query() {
        let args = search_call(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "tool registry behavior".into(),
                path: None,
                limit: None,
            },
        );

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["query"], "tool registry behavior");
        assert_eq!(args["limit"], DEFAULT_SEARCH_LIMIT);
        assert!(args.get("name_pattern").is_none());
    }

    #[test]
    fn mixed_declaration_query_maps_to_graph_search() {
        let args = search_call(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "enum ProviderKind search provider".into(),
                path: None,
                limit: Some(10),
            },
        );

        assert_eq!(args["query"], "enum ProviderKind search provider");
        assert!(args.get("pattern").is_none());
    }

    #[test]
    fn symbol_search_maps_to_name_pattern() {
        let args = search_call(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "WebSearchTool".into(),
                path: None,
                limit: Some(30),
            },
        );

        assert_eq!(args["name_pattern"], ".*WebSearchTool.*");
        assert_eq!(args["limit"], MAX_SEARCH_LIMIT);
        assert!(args.get("query").is_none());
    }

    #[test]
    fn constant_search_is_rejected_with_grep_guidance() {
        let error = search_request(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "WEB_SEARCH".into(),
                path: None,
                limit: Some(7),
            },
        )
        .expect_err("constant searches should use Grep");

        assert!(error.contains("Use Grep"));
        assert!(error.contains("constants"));
    }

    #[test]
    fn path_scoped_symbol_search_uses_file_pattern() {
        let args = search_call(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "WebSearchTool".into(),
                path: Some("/home/alice/code/cersei/crates/cersei-tools/src".into()),
                limit: Some(10),
            },
        );

        assert_eq!(args["name_pattern"], ".*WebSearchTool.*");
        assert_eq!(args["file_pattern"], "crates/cersei-tools/src");
        assert!(args.get("query").is_none());
    }

    #[test]
    fn path_scoped_natural_search_is_rejected() {
        let error = search_request(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "ProviderKind enum search provider".into(),
                path: Some("crates/cersei-tools/src".into()),
                limit: Some(10),
            },
        )
        .expect_err("BM25 graph query does not support path filtering");

        assert!(error.contains("path filters only apply to symbol-name searches"));
        assert!(error.contains("search without `path`"));
    }

    #[test]
    fn punctuation_search_is_rejected_with_grep_guidance() {
        let error = search_request(
            "home-alice-code-cersei",
            Path::new("/home/alice/code/cersei"),
            &SearchInput {
                query: "WebSearchTool::name".into(),
                path: Some("*.rs".into()),
                limit: Some(10),
            },
        )
        .expect_err("punctuation-heavy searches should use Grep");

        assert!(error.contains("path filters only apply"));
    }

    #[test]
    fn trace_maps_to_trace_path_arguments() {
        let args = trace_args("home-alice-code-cersei", "build_agent", "outbound", Some(4));

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(args["function_name"], "build_agent");
        assert_eq!(args["mode"], "calls");
        assert_eq!(args["direction"], "outbound");
        assert_eq!(args["depth"], 4);
    }

    #[test]
    fn open_maps_to_get_code_snippet_arguments() {
        let args = open_args(
            "home-alice-code-cersei",
            "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent",
            Some(true),
        );

        assert_eq!(args["project"], "home-alice-code-cersei");
        assert_eq!(
            args["qualified_name"],
            "home-alice-code-cersei.crates.mimir-cli.src.agent.mod.build_agent"
        );
        assert_eq!(args["include_neighbors"], true);
    }
}
