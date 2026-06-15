use super::super::kind::{
    GET_CODE_SNIPPET_TOOL, SEARCH_CODE_TOOL, SEARCH_GRAPH_TOOL, TRACE_PATH_TOOL,
};
use super::anchors::{
    anchor_from_node, append_file_match_block, append_raw_match_block, append_search_result_block,
    append_trace_section, file_anchor, node_file_span, open_symbol_command, raw_match_anchor,
    read_command_from_node, search_anchor_from_node, trace_anchors,
};
use super::retrieval_profile::{
    append_search_subject_fields, codebase_result_metadata, copy_arg_field, extra_metadata,
    search_subject_label,
};
use crate::{
    RetrievalKind, RetrievalProfile, ToolDisplayKind, ToolOutputProfile, ToolPresentation,
};
use serde_json::{Value, json};

const MAX_RAW_TEXT_MATCH_LINES: usize = 6;

#[derive(Debug)]
pub(super) struct FormattedOutput {
    pub(super) content: String,
    pub(super) metadata: Value,
    pub(super) profile: Option<ToolOutputProfile>,
    pub(super) presentation: ToolPresentation,
}

pub(super) fn format_codebase_output(
    public_tool: &str,
    mcp_tool: &str,
    value: &Value,
    args: &Value,
) -> Option<FormattedOutput> {
    match mcp_tool {
        SEARCH_GRAPH_TOOL => format_search_graph(public_tool, value, args),
        SEARCH_CODE_TOOL => Some(format_search_code(public_tool, value, args)),
        TRACE_PATH_TOOL => format_trace_path(public_tool, value),
        GET_CODE_SNIPPET_TOOL => format_code_snippet(public_tool, value),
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

    let mut lines = vec![format!("{public_tool} results")];
    append_search_subject_fields(&mut lines, args);
    lines.push(format!("mode: {mode}"));
    lines.push(format!("total: {total}"));
    lines.push(format!("shown: {}", results.len()));

    if results.is_empty() {
        lines.push(
            "No indexed symbols matched. For exact strings or path-scoped text, use search_text."
                .into(),
        );
    }

    for (index, result) in results.iter().enumerate() {
        append_search_result_block(&mut lines, index + 1, result);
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
    let presentation = codebase_presentation(args, total == 0);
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
        presentation,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "text search formatting keeps sidecar variants and metadata in one place"
)]
fn format_search_code(public_tool: &str, value: &Value, args: &Value) -> FormattedOutput {
    let results = value
        .get("results")
        .and_then(Value::as_array)
        .map_or(&[] as &[Value], Vec::as_slice);
    let raw_matches = value
        .get("raw_matches")
        .and_then(Value::as_array)
        .map_or(&[] as &[Value], Vec::as_slice);
    let files = value
        .get("files")
        .and_then(Value::as_array)
        .map_or(&[] as &[Value], Vec::as_slice);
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

    let mut lines = vec![format!("{public_tool} results")];
    append_search_subject_fields(&mut lines, args);
    lines.push(format!("total: {total_results}"));
    lines.push(format!("shown: {shown_count}"));
    if let Some(total_grep_matches) = total_grep_matches {
        lines.push(format!("total_grep_matches: {total_grep_matches}"));
    }
    if let Some(raw_match_count) = raw_match_count {
        lines.push(format!("raw_match_count: {raw_match_count}"));
    }

    if results.is_empty() && raw_matches.is_empty() && files.is_empty() {
        lines.push(
            "No exact text matches found. For symbols, concepts, routes, or call flow, use find_code."
                .into(),
        );
    }

    for (index, result) in results.iter().enumerate() {
        append_search_result_block(&mut lines, index + 1, result);
    }

    if results.is_empty() {
        for (index, raw_match) in raw_matches
            .iter()
            .take(MAX_RAW_TEXT_MATCH_LINES)
            .enumerate()
        {
            append_raw_match_block(&mut lines, index + 1, raw_match);
        }
    }

    if results.is_empty() && raw_matches.is_empty() {
        for (index, file) in files.iter().take(MAX_RAW_TEXT_MATCH_LINES).enumerate() {
            append_file_match_block(&mut lines, index + 1, file);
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

    FormattedOutput {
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
        presentation: codebase_presentation(args, total_results == 0 && shown == 0),
    }
}

fn format_code_snippet(_public_tool: &str, value: &Value) -> Option<FormattedOutput> {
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
    let numbered_source =
        line_numbered_source(source, value.get("start_line").and_then(Value::as_u64));

    let mut content = String::from("Opened symbol\n");
    content.push_str("name: ");
    content.push_str(name);
    content.push('\n');
    content.push_str("kind: ");
    content.push_str(label);
    content.push('\n');
    content.push_str("file: ");
    content.push_str(&span);
    content.push('\n');
    if let Some(read_hint) = read_command_from_node(value) {
        content.push_str("read: ");
        content.push_str(&read_hint);
        content.push('\n');
    }
    if let Some(qualified_name) = qualified_name {
        content.push_str("open: ");
        content.push_str(&open_symbol_command(qualified_name));
        content.push('\n');
    }
    content.push_str("source:\n");
    content.push_str(&numbered_source);
    if !numbered_source.ends_with('\n') {
        content.push('\n');
    }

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
        presentation: with_summary_if_present(
            ToolPresentation::new(ToolDisplayKind::Codebase),
            qualified_name.unwrap_or(name),
        ),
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

    let mut lines = vec![
        format!("{public_tool} trace"),
        format!("function: {function}"),
        format!("mode: {mode}"),
        format!("direction: {direction}"),
        format!("callers: {inbound_count}"),
        format!("callees: {outbound_count}"),
    ];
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
        presentation: with_summary_if_present(
            if shown == 0 {
                ToolPresentation::no_matches(ToolDisplayKind::Codebase)
            } else {
                ToolPresentation::new(ToolDisplayKind::Codebase)
            },
            function,
        ),
    })
}

fn codebase_presentation(args: &Value, no_matches: bool) -> ToolPresentation {
    let presentation = if no_matches {
        ToolPresentation::no_matches(ToolDisplayKind::Codebase)
    } else {
        ToolPresentation::new(ToolDisplayKind::Codebase)
    };

    with_summary_if_present(presentation, search_subject_label(args))
}

fn with_summary_if_present(
    presentation: ToolPresentation,
    summary: impl Into<String>,
) -> ToolPresentation {
    let summary = summary.into();
    if summary.is_empty() {
        presentation
    } else {
        presentation.with_summary(summary)
    }
}
