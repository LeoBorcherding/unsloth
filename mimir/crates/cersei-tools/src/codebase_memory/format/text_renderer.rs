use super::super::kind::CodebaseToolKind;
use super::anchors::{
    anchor_from_node, append_file_match_block, append_raw_match_block, append_search_result_block,
    append_text_search_result_block, append_trace_section, file_anchor, node_file_span,
    raw_match_anchor, search_anchor_from_node, text_search_anchor_from_node,
    text_search_suppressed_open_anchor, trace_anchors,
};
use super::retrieval_profile::{
    append_search_subject_fields, codebase_result_metadata, copy_arg_field, extra_metadata,
    search_subject_label,
};
use crate::{
    RetrievalAnchor, RetrievalKind, RetrievalProfile, ToolDisplayKind, ToolOutputProfile,
    ToolPresentation,
};
use serde_json::{Value, json};

const MAX_RAW_TEXT_MATCH_LINES: usize = 6;
const MAX_GRAPH_SEARCH_RESULT_BLOCKS: usize = 5;
const MAX_GRAPH_SEARCH_PROFILE_ANCHORS: usize = 5;
const MAX_TEXT_SEARCH_RESULT_BLOCKS: usize = 5;
const MAX_TEXT_SEARCH_PROFILE_ANCHORS: usize = 5;

#[derive(Debug)]
pub(super) struct FormattedOutput {
    pub(super) content: String,
    pub(super) metadata: Value,
    pub(super) profile: Option<ToolOutputProfile>,
    pub(super) presentation: ToolPresentation,
}

pub(super) fn format_codebase_output(
    kind: CodebaseToolKind,
    value: &Value,
    args: &Value,
) -> Option<FormattedOutput> {
    let public_tool = kind.name();
    match kind {
        CodebaseToolKind::FindCodeContext
        | CodebaseToolKind::ReadCodeContext
        | CodebaseToolKind::CheckCodeImpact => None,
        CodebaseToolKind::FindCode => format_search_graph(public_tool, value, args),
        CodebaseToolKind::SearchText => Some(format_search_code(public_tool, value, args)),
        CodebaseToolKind::FindCallers | CodebaseToolKind::TraceSymbol => {
            format_trace_path(public_tool, value)
        }
        CodebaseToolKind::OpenSymbol => format_code_snippet(public_tool, value),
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

    let display_results = collapsed_search_results(results);
    let shown_results = display_results
        .iter()
        .take(MAX_GRAPH_SEARCH_RESULT_BLOCKS)
        .collect::<Vec<_>>();

    let mut lines = vec![format!("{public_tool} results")];
    append_search_subject_fields(&mut lines, args);
    lines.push(format!("mode: {mode}"));
    lines.push(format!("total: {total}"));
    lines.push(format!("shown: {}", shown_results.len()));

    if results.is_empty() {
        lines.push(
            "No indexed symbols matched. For exact strings or path-scoped text, use search_text."
                .into(),
        );
    }

    for (index, result) in shown_results.iter().enumerate() {
        append_search_result_block(&mut lines, index + 1, result);
    }

    if has_more || shown_results.len() < display_results.len() {
        lines.push(
            "More results available; open a returned open: handle or narrow the query.".into(),
        );
    }

    let anchors = display_results
        .iter()
        .take(MAX_GRAPH_SEARCH_PROFILE_ANCHORS)
        .map(search_anchor_from_node)
        .collect::<Vec<_>>();
    let shown = u64::try_from(shown_results.len()).unwrap_or(u64::MAX);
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

fn collapsed_search_results(results: &[Value]) -> Vec<Value> {
    let mut display_results = Vec::new();
    for result in results {
        let Some(path) = route_path(result) else {
            display_results.push(result.clone());
            continue;
        };

        if let Some(existing) = display_results
            .iter_mut()
            .find(|candidate| route_path(candidate).as_deref() == Some(path.as_str()))
        {
            append_route_method(existing, result);
        } else {
            let mut route = result.clone();
            append_route_method(&mut route, result);
            display_results.push(route);
        }
    }
    display_results
}

fn route_path(value: &Value) -> Option<String> {
    let label = value.get("label").and_then(Value::as_str)?;
    if label != "Route" {
        return None;
    }
    value
        .get("path")
        .or_else(|| value.get("route"))
        .or_else(|| value.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(ToString::to_string)
}

fn append_route_method(target: &mut Value, source: &Value) {
    let Some(method) = route_method(source) else {
        return;
    };
    let Some(target) = target.as_object_mut() else {
        return;
    };
    let entry = target
        .entry("route_methods".to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    let Value::Array(methods) = entry else {
        return;
    };
    if !methods
        .iter()
        .any(|value| value.as_str() == Some(method.as_str()))
    {
        methods.push(Value::String(method));
    }
}

fn route_method(value: &Value) -> Option<String> {
    value
        .get("method")
        .or_else(|| value.get("http_method"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|method| !method.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            value
                .get("qualified_name")
                .and_then(Value::as_str)
                .and_then(|qualified_name| {
                    qualified_name
                        .strip_prefix("__route__")
                        .and_then(|rest| rest.split_once("__"))
                        .map(|(method, _)| method)
                })
                .filter(|method| !method.is_empty())
                .map(ToString::to_string)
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
    let shown_count = text_search_shown_count(results, raw_matches, files);
    let shown = u64::try_from(shown_count).unwrap_or(u64::MAX);
    let has_more = total_results > shown;

    let mut lines = vec![format!("{public_tool} results")];
    append_search_subject_fields(&mut lines, args);
    lines.push(format!(
        "regex: {}",
        args.get("regex").and_then(Value::as_bool).unwrap_or(false)
    ));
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

    if !raw_matches.is_empty() {
        lines.push("Exact text matches:".to_string());
        for (index, raw_match) in raw_matches
            .iter()
            .take(MAX_RAW_TEXT_MATCH_LINES)
            .enumerate()
        {
            append_raw_match_block(&mut lines, index + 1, raw_match);
        }
    }

    if !results.is_empty() {
        if !raw_matches.is_empty() {
            lines.push("Graph-enriched containing symbols:".to_string());
        }
        for (index, result) in results
            .iter()
            .take(MAX_TEXT_SEARCH_RESULT_BLOCKS)
            .enumerate()
        {
            append_text_search_result_block(&mut lines, index + 1, result);
        }
    }

    if results.is_empty() && raw_matches.is_empty() {
        for (index, file) in files.iter().take(MAX_RAW_TEXT_MATCH_LINES).enumerate() {
            append_file_match_block(&mut lines, index + 1, file);
        }
    }

    if has_more {
        lines.push(
            "More text results available; open a returned open_candidate or rerun search_text with path/path_filter. Do not page broad unscoped text results."
                .into(),
        );
    }

    let anchors = raw_matches
        .iter()
        .take(MAX_RAW_TEXT_MATCH_LINES)
        .map(raw_match_anchor)
        .chain(
            results
                .iter()
                .take(MAX_TEXT_SEARCH_PROFILE_ANCHORS)
                .map(text_search_anchor_from_node),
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
        (
            "effective_regex",
            Value::from(args.get("regex").and_then(Value::as_bool).unwrap_or(false)),
        ),
        (
            "suppressed_open_anchor",
            Value::from(results.iter().any(text_search_suppressed_open_anchor)),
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

fn text_search_shown_count(results: &[Value], raw_matches: &[Value], files: &[Value]) -> usize {
    if !results.is_empty() {
        results.len().min(MAX_TEXT_SEARCH_RESULT_BLOCKS)
    } else if !raw_matches.is_empty() {
        raw_matches.len().min(MAX_RAW_TEXT_MATCH_LINES)
    } else {
        files.len().min(MAX_RAW_TEXT_MATCH_LINES)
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
    let mut content = line_numbered_source(source, value.get("start_line").and_then(Value::as_u64));
    if !content.ends_with('\n') {
        content.push('\n');
    }
    let anchor = anchor_from_node(value, name, label, &span);
    let presentation = with_primary_anchor_if_present(
        with_summary_if_present(
            ToolPresentation::new(ToolDisplayKind::Graph),
            qualified_name.unwrap_or(name),
        ),
        &anchor,
    );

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
            anchors: vec![anchor],
        })),
        presentation,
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
                ToolPresentation::no_matches(ToolDisplayKind::Graph)
            } else {
                ToolPresentation::new(ToolDisplayKind::Graph)
            },
            function,
        ),
    })
}

fn codebase_presentation(args: &Value, no_matches: bool) -> ToolPresentation {
    let presentation = if no_matches {
        ToolPresentation::no_matches(ToolDisplayKind::Graph)
    } else {
        ToolPresentation::new(ToolDisplayKind::Graph)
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

fn with_primary_anchor_if_present(
    presentation: ToolPresentation,
    anchor: &RetrievalAnchor,
) -> ToolPresentation {
    if let Some(primary_anchor) = anchor
        .read_hint()
        .or_else(|| anchor.label.clone())
        .or_else(|| anchor.open_handle.clone())
    {
        presentation.with_primary_anchor(primary_anchor)
    } else {
        presentation
    }
}
