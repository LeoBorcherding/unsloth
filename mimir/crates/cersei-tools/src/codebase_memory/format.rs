use super::{
    GET_ARCHITECTURE_TOOL, GET_CODE_SNIPPET_TOOL, SEARCH_CODE_TOOL, SEARCH_GRAPH_TOOL,
    TRACE_PATH_TOOL,
};
use crate::{
    RetrievalAnchor, RetrievalKind, RetrievalProfile, ToolOutputProfile, ToolResult, tool_names,
};
use serde_json::{Map, Value, json};
use std::path::Path;

const MAX_RAW_TEXT_MATCH_LINES: usize = 6;
const MAX_RAW_JSON_CHARS: usize = 4_000;

#[derive(Debug)]
struct FormattedOutput {
    content: String,
    metadata: Value,
    profile: Option<ToolOutputProfile>,
}

pub(super) fn tool_result_from_output(
    public_tool: &str,
    mcp_tool: &str,
    project: &str,
    args: &Value,
    output: &str,
) -> ToolResult {
    let mut metadata = json!({
        "source": "codebase_memory",
        "tool": public_tool,
        "mcp_tool": mcp_tool,
        "project": project,
        "arguments": args,
    });

    let Some(parsed) = parse_last_json_line(output) else {
        set_metadata_field(&mut metadata, "format", json!("raw"));
        return ToolResult::success(output).with_metadata(metadata);
    };

    if let Some(message) = codebase_error_message(mcp_tool, &parsed, args) {
        set_metadata_field(&mut metadata, "format", json!("error"));
        append_codebase_error_metadata(&mut metadata, mcp_tool, args);
        return ToolResult::error(message).with_metadata(metadata);
    }

    if let Some(formatted) = format_codebase_output(public_tool, mcp_tool, &parsed, args) {
        metadata = with_metadata_fields(metadata, &formatted.metadata);
        let mut result = ToolResult::success(formatted.content).with_metadata(metadata);
        if let Some(profile) = formatted.profile {
            result = result.with_output_profile(profile);
        }
        result
    } else {
        set_metadata_field(&mut metadata, "format", json!("raw_json"));
        ToolResult::success(compact_raw_json_capped(&parsed)).with_metadata(metadata)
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

pub(super) fn codebase_tool_error(tool_name: &str, error: impl std::fmt::Display) -> String {
    let mut message = format!("Codebase tool failed: {error}");
    append_codebase_recovery_hint(tool_name, None, &mut message);
    message
}

fn codebase_error_message(tool_name: &str, value: &Value, args: &Value) -> Option<String> {
    let error = value.get("error").and_then(Value::as_str)?;
    let mut message = format!("Codebase tool failed: {error}");
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        message.push_str("\nHint: ");
        message.push_str(hint);
    }
    append_codebase_recovery_hint(tool_name, Some(args), &mut message);
    Some(message)
}

fn append_codebase_recovery_hint(tool_name: &str, args: Option<&Value>, message: &mut String) {
    if tool_name == GET_CODE_SNIPPET_TOOL {
        message.push_str(
            "\nHint: copy an exact `open:` handle from CodebaseGraphSearch or CodebaseTextSearch. \
Do not construct qualified names. Use Read for file/module paths.",
        );
    }
    if tool_name == TRACE_PATH_TOOL {
        message.push_str("\nRecovery: run CodebaseGraphSearch");
        if let Some(pattern) = args.and_then(trace_recovery_name_pattern) {
            message.push_str(" with name_pattern=");
            message.push_str(&serde_json::to_string(&pattern).unwrap_or_else(|_| pattern.clone()));
        }
        message.push_str(
            ", then retry CodebaseTrace with the returned exact qualified_name/open handle. Do not guess handles.",
        );
    }
}

fn append_codebase_error_metadata(metadata: &mut Value, tool_name: &str, args: &Value) {
    if tool_name != TRACE_PATH_TOOL {
        return;
    }

    set_metadata_field(
        metadata,
        "recovery_tool",
        json!(tool_names::CODEBASE_GRAPH_SEARCH),
    );
    if let Some(pattern) = trace_recovery_name_pattern(args) {
        set_metadata_field(metadata, "recovery_name_pattern", json!(pattern));
    }
    set_metadata_field(
        metadata,
        "recovery_action",
        json!(
            "Search exact symbol candidates, then retry CodebaseTrace with a returned qualified_name/open handle."
        ),
    );
}

fn trace_recovery_name_pattern(args: &Value) -> Option<String> {
    let function_name = args.get("function_name").and_then(Value::as_str)?;
    let parts = function_name
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(regex_escape)
        .collect::<Vec<_>>();

    if parts.is_empty() {
        Some(format!(".*{}.*", regex_escape(function_name)))
    } else {
        Some(format!(".*{}.*", parts.join(".*")))
    }
}

fn regex_escape(value: &str) -> String {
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

fn format_codebase_output(
    public_tool: &str,
    mcp_tool: &str,
    value: &Value,
    args: &Value,
) -> Option<FormattedOutput> {
    match mcp_tool {
        SEARCH_GRAPH_TOOL => format_search_graph(public_tool, value, args),
        SEARCH_CODE_TOOL => format_search_code(public_tool, value, args),
        TRACE_PATH_TOOL => format_trace_path(public_tool, value),
        GET_CODE_SNIPPET_TOOL => format_code_snippet(public_tool, value),
        GET_ARCHITECTURE_TOOL => Some(format_architecture(public_tool, value, args)),
        _ => None,
    }
}

fn format_search_graph(public_tool: &str, value: &Value, args: &Value) -> Option<FormattedOutput> {
    let (results, result_field) = value
        .get("results")
        .and_then(Value::as_array)
        .map(|results| (results, "results"))
        .or_else(|| {
            value
                .get("semantic_results")
                .and_then(Value::as_array)
                .map(|results| (results, "semantic_results"))
        })?;
    let total = value
        .get("total")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64::try_from(results.len()).unwrap_or(u64::MAX));
    let mode = value.get("search_mode").and_then(Value::as_str).unwrap_or(
        if result_field == "semantic_results" {
            "semantic"
        } else {
            "search"
        },
    );
    let has_more = value
        .get("has_more")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let subject = search_subject(args);
    let mut lines = vec![format!(
        "{public_tool}: {subject}{total} total {mode} results; showing {}.",
        results.len()
    )];

    if results.is_empty() {
        lines.push(
            "No indexed symbols matched. For exact strings or path-scoped text, use CodebaseTextSearch."
                .into(),
        );
    }

    for (index, result) in results.iter().enumerate() {
        lines.push(format_search_result_line(index + 1, result));
    }

    if has_more {
        lines.push(
            "More results available; open/read a returned result or narrow the query.".into(),
        );
    }

    let anchors = results
        .iter()
        .map(search_anchor_from_node)
        .collect::<Vec<_>>();
    let shown = u64::try_from(results.len()).unwrap_or(u64::MAX);
    Some(FormattedOutput {
        content: lines.join("\n"),
        metadata: codebase_result_metadata(
            "codebase_graph_search",
            total,
            shown,
            has_more,
            args,
            anchors.len(),
            extra_metadata([("search_mode", Value::String(mode.to_string()))]),
        ),
        profile: Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: search_subject_label(args),
            total: Some(total),
            shown: Some(shown),
            anchors,
        })),
    })
}

fn format_search_code(public_tool: &str, value: &Value, args: &Value) -> Option<FormattedOutput> {
    let results = value
        .get("results")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let raw_matches = value
        .get("raw_matches")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let files = value
        .get("files")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let total_results = value
        .get("total_results")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64::try_from(results.len() + files.len()).unwrap_or(u64::MAX));
    let total_grep_matches = value.get("total_grep_matches").and_then(Value::as_u64);
    let raw_match_count = value.get("raw_match_count").and_then(Value::as_u64);
    let shown_count = if !results.is_empty() {
        results.len()
    } else if !raw_matches.is_empty() {
        raw_matches.len().min(MAX_RAW_TEXT_MATCH_LINES)
    } else {
        files.len().min(MAX_RAW_TEXT_MATCH_LINES)
    };
    let shown = u64::try_from(shown_count).unwrap_or(u64::MAX);
    let has_more = total_results > shown;

    let subject = search_subject(args);
    let mut lines = vec![format!(
        "{public_tool}: {subject}{total_results} total text results; showing {shown_count}."
    )];

    if results.is_empty() && raw_matches.is_empty() && files.is_empty() {
        lines.push(
            "No exact text matches found. For symbols, concepts, routes, or call flow, use CodebaseGraphSearch."
                .into(),
        );
    }

    for (index, result) in results.iter().enumerate() {
        lines.push(format_search_result_line(index + 1, result));
    }

    if results.is_empty() {
        for (index, raw_match) in raw_matches
            .iter()
            .take(MAX_RAW_TEXT_MATCH_LINES)
            .enumerate()
        {
            lines.push(format_raw_match_line(index + 1, raw_match));
        }
    }

    if results.is_empty() && raw_matches.is_empty() {
        for (index, file) in files.iter().take(MAX_RAW_TEXT_MATCH_LINES).enumerate() {
            lines.push(format_file_match_line(index + 1, file));
        }
    }

    if has_more {
        lines.push(
            "More text results available; open/read a returned anchor or narrow the query/path."
                .into(),
        );
    }

    let anchors = results
        .iter()
        .map(search_anchor_from_node)
        .chain(
            raw_matches
                .iter()
                .take(MAX_RAW_TEXT_MATCH_LINES)
                .map(raw_match_anchor),
        )
        .chain(
            files
                .iter()
                .take(MAX_RAW_TEXT_MATCH_LINES)
                .filter_map(file_anchor),
        )
        .collect::<Vec<_>>();

    let mut extra = extra_metadata([
        (
            "total_grep_matches",
            total_grep_matches.map_or(Value::Null, Value::from),
        ),
        (
            "raw_match_count",
            raw_match_count.map_or(Value::Null, Value::from),
        ),
    ]);
    copy_arg_field(args, &mut extra, "path_filter");

    Some(FormattedOutput {
        content: lines.join("\n"),
        metadata: codebase_result_metadata(
            "codebase_text_search",
            total_results,
            shown,
            has_more,
            args,
            anchors.len(),
            extra,
        ),
        profile: Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Search,
            subject: search_subject_label(args),
            total: Some(total_results),
            shown: Some(shown),
            anchors,
        })),
    })
}

fn format_code_snippet(public_tool: &str, value: &Value) -> Option<FormattedOutput> {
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
    let numbered_source =
        line_numbered_source(source, value.get("start_line").and_then(Value::as_u64));

    let mut content = format!("{public_tool}: {name} [{label}] {span}\n");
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
    content.push_str(&numbered_source);
    if !numbered_source.ends_with('\n') {
        content.push('\n');
    }
    content.push_str(fence);

    Some(FormattedOutput {
        content,
        metadata: json!({
            "format": "codebase_open",
            "total": 1,
            "shown": 1,
            "zero_result": false,
            "anchor_count": 1,
            "name": name,
            "qualified_name": qualified_name,
            "label": label,
            "file_path": file_path,
            "start_line": value.get("start_line").and_then(Value::as_u64),
            "end_line": value.get("end_line").and_then(Value::as_u64),
        }),
        profile: Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Source,
            subject: qualified_name.unwrap_or(name).to_string(),
            total: Some(1),
            shown: Some(1),
            anchors: vec![anchor_from_node(value, name, label, &span)],
        })),
    })
}

fn line_numbered_source(source: &str, start_line: Option<u64>) -> String {
    let Some(start_line) = start_line else {
        return source.to_string();
    };

    source
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let offset = u64::try_from(index).unwrap_or(u64::MAX);
            format!("{:>4} | {line}", start_line.saturating_add(offset))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_trace_path(public_tool: &str, value: &Value) -> Option<FormattedOutput> {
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
    let shown = u64::try_from(inbound_count + outbound_count).unwrap_or(u64::MAX);
    let anchors = trace_anchors(inbound_nodes, outbound_nodes);

    let mut lines = vec![format!("{public_tool}: {function} ({mode}, {direction}).")];
    append_trace_section(&mut lines, "Callers", "No callers found.", inbound_nodes);
    append_trace_section(&mut lines, "Callees", "No callees found.", outbound_nodes);

    Some(FormattedOutput {
        content: lines.join("\n"),
        metadata: json!({
            "format": "codebase_trace",
            "function": function,
            "direction": direction,
            "mode": mode,
            "total": shown,
            "shown": shown,
            "zero_result": shown == 0,
            "anchor_count": anchors.len(),
            "callers": inbound_count,
            "callees": outbound_count,
        }),
        profile: Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Trace,
            subject: function.to_string(),
            total: Some(shown),
            shown: Some(shown),
            anchors,
        })),
    })
}

fn format_architecture(public_tool: &str, value: &Value, args: &Value) -> FormattedOutput {
    let subject = search_subject_label(args);
    let mut lines = vec![if subject.is_empty() {
        format!("{public_tool}: architecture overview.")
    } else {
        format!("{public_tool}: architecture overview; {subject}.")
    }];

    for (key, label) in [
        ("languages", "languages"),
        ("packages", "packages"),
        ("services", "services"),
        ("routes", "routes"),
        ("entry_points", "entry points"),
        ("hotspots", "hotspots"),
        ("boundaries", "boundaries"),
        ("layers", "layers"),
        ("dependencies", "dependencies"),
        ("clusters", "clusters"),
    ] {
        append_count_line(&mut lines, value, key, label);
    }

    if lines.len() == 1 {
        lines.push(compact_raw_json_capped(value));
    }

    FormattedOutput {
        content: lines.join("\n"),
        metadata: json!({
            "format": "codebase_overview",
            "total": 1,
            "shown": 1,
            "zero_result": false,
            "anchor_count": 0,
        }),
        profile: Some(ToolOutputProfile::Retrieval(RetrievalProfile {
            kind: RetrievalKind::Overview,
            subject,
            total: Some(1),
            shown: Some(1),
            anchors: Vec::new(),
        })),
    }
}

fn append_count_line(lines: &mut Vec<String>, value: &Value, key: &str, label: &str) {
    if let Some(items) = value.get(key).and_then(Value::as_array) {
        lines.push(format!("{label}: {}", items.len()));
    }
}

fn codebase_result_metadata(
    format: &str,
    total: u64,
    shown: u64,
    has_more: bool,
    args: &Value,
    anchor_count: usize,
    extra: Map<String, Value>,
) -> Value {
    let mut metadata = Map::new();
    metadata.insert("format".to_string(), Value::String(format.to_string()));
    metadata.insert("total".to_string(), Value::from(total));
    metadata.insert("shown".to_string(), Value::from(shown));
    metadata.insert("has_more".to_string(), Value::from(has_more));
    metadata.insert("zero_result".to_string(), Value::from(total == 0));
    metadata.insert("anchor_count".to_string(), Value::from(anchor_count));
    copy_arg_field(args, &mut metadata, "query");
    copy_arg_field(args, &mut metadata, "name_pattern");
    copy_arg_field(args, &mut metadata, "qn_pattern");
    copy_arg_field(args, &mut metadata, "pattern");
    copy_arg_field(args, &mut metadata, "path_filter");
    metadata.extend(extra);
    Value::Object(metadata)
}

fn extra_metadata<const N: usize>(items: [(&str, Value); N]) -> Map<String, Value> {
    items
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

fn copy_arg_field(args: &Value, target: &mut Map<String, Value>, key: &str) {
    if let Some(value) = args.get(key) {
        target.insert(key.to_string(), value.clone());
    }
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
    let name = node_name(value);
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    format_result_line(index, name, label, &node_file_span(value), value)
}

fn search_anchor_from_node(value: &Value) -> RetrievalAnchor {
    let name = node_name(value);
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

fn node_name(value: &Value) -> &str {
    value
        .get("name")
        .or_else(|| value.get("node"))
        .and_then(Value::as_str)
        .unwrap_or("<unknown>")
}

fn format_raw_match_line(index: usize, value: &Value) -> String {
    let path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .or_else(|| value.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("<unknown file>");
    let line = value
        .get("line")
        .or_else(|| value.get("line_number"))
        .or_else(|| value.get("line_no"))
        .and_then(Value::as_u64);
    let text = value
        .get("text")
        .or_else(|| value.get("line_text"))
        .or_else(|| value.get("match"))
        .and_then(Value::as_str)
        .map(compact_summary_value)
        .unwrap_or_default();
    let read_hint = RetrievalAnchor {
        label: None,
        read_path: Some(path.to_string()),
        start_line: line,
        end_line: None,
        open_handle: None,
    }
    .read_hint()
    .unwrap_or_else(|| path.to_string());

    if text.is_empty() {
        format!("{index}. {path}; read: {read_hint}")
    } else {
        format!("{index}. {path}: {text}; read: {read_hint}")
    }
}

fn raw_match_anchor(value: &Value) -> RetrievalAnchor {
    let path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .or_else(|| value.get("path"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let line = value
        .get("line")
        .or_else(|| value.get("line_number"))
        .or_else(|| value.get("line_no"))
        .and_then(Value::as_u64);

    RetrievalAnchor {
        label: path.clone(),
        read_path: path,
        start_line: line,
        end_line: None,
        open_handle: None,
    }
}

fn format_file_match_line(index: usize, value: &Value) -> String {
    let path = value.as_str().unwrap_or("<unknown file>");
    format!("{index}. {path}; read: {path}")
}

fn file_anchor(value: &Value) -> Option<RetrievalAnchor> {
    let path = value.as_str()?.to_string();
    Some(RetrievalAnchor {
        label: Some(path.clone()),
        read_path: Some(path),
        start_line: None,
        end_line: None,
        open_handle: None,
    })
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
    if let Some(pattern) = args.get("qn_pattern").and_then(Value::as_str) {
        parts.push(format!("qn_pattern=\"{}\"", compact_summary_value(pattern)));
    }
    if let Some(pattern) = args.get("pattern").and_then(Value::as_str) {
        parts.push(format!("pattern=\"{}\"", compact_summary_value(pattern)));
    }
    if let Some(path) = args.get("file_pattern").and_then(Value::as_str) {
        parts.push(format!("file_pattern=\"{}\"", compact_summary_value(path)));
    }
    if let Some(path) = args.get("path_filter").and_then(Value::as_str) {
        parts.push(format!("path_filter=\"{}\"", compact_summary_value(path)));
    }

    parts.join("; ")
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

fn compact_raw_json_capped(value: &Value) -> String {
    let mut content = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    if content.len() > MAX_RAW_JSON_CHARS {
        let end = char_boundary_at_or_before(&content, MAX_RAW_JSON_CHARS);
        content.truncate(end);
        content.push_str("\n[truncated]");
    }
    content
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
