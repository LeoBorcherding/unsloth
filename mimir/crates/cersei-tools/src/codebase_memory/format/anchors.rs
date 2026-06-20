use crate::RetrievalAnchor;
use serde_json::Value;

use super::schema::compact_summary_value;

pub(super) fn has_file_anchor(value: &Value) -> bool {
    value
        .get("file")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .is_some()
}

pub(super) fn read_hint_from_node(value: &Value) -> Option<String> {
    let file_path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())?;
    let matched_line = first_match_line(value);
    let start_line = matched_line.or_else(|| line_field(value, "start_line"));
    let end_line = matched_line.or_else(|| line_field(value, "end_line"));
    Some(format_file_span(file_path, start_line, end_line))
}

pub(super) fn open_symbol_anchor(qualified_name: &str) -> String {
    qualified_name.to_string()
}

pub(super) fn append_trace_section(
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
        lines.push(format!("{index}.", index = index + 1));
        let name = node_name(node);
        lines.push(format!("name: {name}"));
        if let Some(label) = node.get("label").and_then(Value::as_str) {
            lines.push(format!("kind: {label}"));
        }
        let hop = node.get("hop").and_then(Value::as_u64);
        if let Some(hop) = hop {
            lines.push(format!("hop: {hop}"));
        }
        if has_file_anchor(node) {
            lines.push(format!("file: {}", node_file_span(node)));
        }
        if let Some(qualified_name) = node.get("qualified_name").and_then(Value::as_str) {
            lines.push(format!("open: {}", open_symbol_anchor(qualified_name)));
        } else if let Some(read_hint) = read_hint_from_node(node) {
            lines.push(format!("read: {read_hint}"));
        }
    }
}

pub(super) fn append_search_result_block(lines: &mut Vec<String>, index: usize, value: &Value) {
    let name = node_name(value);
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    lines.push(format!("{index}."));
    lines.push(format!("name: {name}"));
    lines.push(format!("kind: {label}"));
    if has_file_anchor(value) {
        lines.push(format!("file: {}", node_file_span(value)));
    }
    append_route_methods(lines, value);
    if node_has_open_anchor(value) {
        append_open_anchor_line(lines, value, "open");
    } else {
        append_read_hint_line(lines, value);
    }
}

pub(super) fn append_text_search_result_block(
    lines: &mut Vec<String>,
    index: usize,
    value: &Value,
) {
    let name = node_name(value);
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    lines.push(format!("{index}."));
    lines.push(format!("name: {name}"));
    lines.push(format!(
        "kind: {label} (graph-enriched containing symbol; verify by opening source)"
    ));
    if has_file_anchor(value) {
        lines.push(format!("file: {}", node_file_span(value)));
    }
    if let Some(match_line) = first_match_line(value) {
        lines.push(format!("match_line: {match_line}"));
    }
    if let Some(qualified_name) = value.get("qualified_name").and_then(Value::as_str) {
        if text_search_open_anchor_is_safe(value) {
            lines.push(format!(
                "open_candidate: {} (open before using identifiers)",
                open_symbol_anchor(qualified_name)
            ));
        } else {
            lines.push(
                "open_candidate: suppressed because the text match is outside this symbol span"
                    .to_string(),
            );
            append_read_hint_line(lines, value);
        }
    } else {
        append_read_hint_line(lines, value);
    }
}

pub(super) fn search_anchor_from_node(value: &Value) -> RetrievalAnchor {
    let name = node_name(value);
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    anchor_from_node(value, name, label, &node_file_span(value))
}

pub(super) fn text_search_anchor_from_node(value: &Value) -> RetrievalAnchor {
    let name = node_name(value);
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Symbol");
    let mut anchor = anchor_from_node(value, name, label, &node_file_span(value));
    anchor.label = anchor
        .label
        .map(|label| format!("{label} (text candidate)"));
    if !text_search_open_anchor_is_safe(value) {
        anchor.open_handle = None;
    }
    anchor
}

pub(super) fn text_search_suppressed_open_anchor(value: &Value) -> bool {
    value
        .get("qualified_name")
        .and_then(Value::as_str)
        .is_some()
        && !text_search_open_anchor_is_safe(value)
}

fn node_name(value: &Value) -> &str {
    value
        .get("name")
        .or_else(|| value.get("node"))
        .and_then(Value::as_str)
        .unwrap_or("<unknown>")
}

fn node_has_open_anchor(value: &Value) -> bool {
    value
        .get("qualified_name")
        .and_then(Value::as_str)
        .is_some_and(|qualified_name| !qualified_name.trim().is_empty())
}

fn append_read_hint_line(lines: &mut Vec<String>, value: &Value) {
    if let Some(read_hint) = read_hint_from_node(value) {
        lines.push(format!("read: {read_hint}"));
    }
}

fn append_open_anchor_line(lines: &mut Vec<String>, value: &Value, key: &str) {
    if let Some(qualified_name) = value.get("qualified_name").and_then(Value::as_str) {
        lines.push(format!("{key}: {}", open_symbol_anchor(qualified_name)));
    }
}

pub(super) fn append_raw_match_block(lines: &mut Vec<String>, index: usize, value: &Value) {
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
    lines.push(format!("{index}."));
    lines.push(format!("file: {}", format_file_span(path, line, line)));
    lines.push(format!("read: {}", format_file_span(path, line, line)));
    if !text.is_empty() {
        lines.push(format!("match: {text}"));
    }
}

pub(super) fn raw_match_anchor(value: &Value) -> RetrievalAnchor {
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

pub(super) fn append_file_match_block(lines: &mut Vec<String>, index: usize, value: &Value) {
    let path = value.as_str().unwrap_or("<unknown file>");
    lines.push(format!("{index}."));
    lines.push(format!("file: {path}"));
    lines.push(format!("read: {path}"));
}

pub(super) fn file_anchor(value: &Value) -> Option<RetrievalAnchor> {
    let path = value.as_str()?.to_string();
    Some(RetrievalAnchor {
        label: Some(path.clone()),
        read_path: Some(path),
        start_line: None,
        end_line: None,
        open_handle: None,
    })
}

pub(super) fn anchor_from_node(
    value: &Value,
    name: &str,
    label: &str,
    span: &str,
) -> RetrievalAnchor {
    let read_path = value
        .get("file")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .map(ToString::to_string);
    let matched_line = first_match_line(value);
    let start_line = matched_line.or_else(|| line_field(value, "start_line"));
    let end_line = matched_line
        .is_none()
        .then(|| line_field(value, "end_line"))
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

pub(super) fn trace_anchors(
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

pub(super) fn node_file_span(value: &Value) -> String {
    let file_path = value
        .get("file_path")
        .or_else(|| value.get("file"))
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .unwrap_or("<unknown file>");
    format_file_span(
        file_path,
        line_field(value, "start_line"),
        line_field(value, "end_line"),
    )
}

fn first_match_line(value: &Value) -> Option<u64> {
    value
        .get("match_lines")
        .and_then(Value::as_array)
        .and_then(|lines| lines.first())
        .and_then(Value::as_u64)
        .filter(|line| *line > 0)
}

fn text_search_open_anchor_is_safe(value: &Value) -> bool {
    let Some(match_lines) = value.get("match_lines").and_then(Value::as_array) else {
        return false;
    };
    if match_lines.is_empty() {
        return false;
    }
    let start_line = value.get("start_line").and_then(Value::as_u64);
    let end_line = value.get("end_line").and_then(Value::as_u64);
    let (Some(start_line), Some(end_line)) = (start_line, end_line) else {
        return false;
    };
    match_lines
        .iter()
        .filter_map(Value::as_u64)
        .all(|line| (start_line..=end_line).contains(&line))
}

fn line_field(value: &Value, key: &str) -> Option<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .filter(|line| *line > 0)
}

fn append_route_methods(lines: &mut Vec<String>, value: &Value) {
    let Some(methods) = value.get("route_methods").and_then(Value::as_array) else {
        return;
    };
    let methods = methods
        .iter()
        .filter_map(Value::as_str)
        .filter(|method| !method.is_empty())
        .collect::<Vec<_>>();
    if !methods.is_empty() {
        lines.push(format!("methods: {}", methods.join(", ")));
    }
}

fn format_file_span(file_path: &str, start_line: Option<u64>, end_line: Option<u64>) -> String {
    match (start_line, end_line) {
        (Some(start), Some(end)) if start != end => format!("{file_path}:{start}-{end}"),
        (Some(line), _) | (_, Some(line)) => format!("{file_path}:{line}"),
        (None, None) => file_path.to_string(),
    }
}
