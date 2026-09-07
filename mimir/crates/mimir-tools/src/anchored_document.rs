use std::path::Path;

use crate::{ToolContext, line_anchors};

#[derive(Debug, Clone)]
pub(crate) struct UpdatedRange {
    pub(crate) final_start: usize,
    pub(crate) final_end: Option<usize>,
}

pub(crate) enum UpdatedContext {
    Empty,
    Snippets(String),
    Omitted(String),
}

pub(crate) fn reconcile(
    ctx: &ToolContext,
    path: &Path,
    lines: &[String],
) -> Result<Vec<String>, line_anchors::AnchorStateError> {
    ctx.tool_runtime.reconcile_line_anchors(path, lines)
}

pub(crate) fn anchored_range(
    all_lines: &[String],
    anchors: &[String],
    start_index: usize,
    end_index: usize,
) -> String {
    line_anchors::format_lines(
        &all_lines[start_index..end_index],
        &anchors[start_index..end_index],
    )
}

pub(crate) fn resolve_anchor(
    label: &str,
    raw_anchor: &str,
    anchors: &[String],
    lines: &[String],
) -> Result<usize, String> {
    if raw_anchor.contains(['\n', '\r']) {
        return Err(format!(
            "{label} contains a newline. Use exactly one full Anchor§line from read_file; for a range, put the first line in anchor and the last line in end_anchor."
        ));
    }
    let parsed = line_anchors::parse_raw_anchor(raw_anchor)
        .map_err(|error| format!("{label} is invalid: {error}"))?;
    let Some(index) = anchors.iter().position(|anchor| anchor == &parsed.word) else {
        return Err(format!(
            "{label} \"{}\" not found in the file. Rerun read_file for the latest affected range with include_anchors=true.",
            parsed.word
        ));
    };
    let actual = &lines[index];
    if parsed.content != *actual {
        return Err(format!(
            "{label} \"{}\" exists, but the provided line content does not match the current file. Expected: {:?}, Provided: {:?}.",
            parsed.word, actual, parsed.content
        ));
    }
    Ok(index)
}

pub(crate) fn updated_context(
    lines: &[String],
    anchors: &[String],
    ranges: &[UpdatedRange],
    context_lines: usize,
    max_context_lines: usize,
) -> UpdatedContext {
    if lines.is_empty() {
        return UpdatedContext::Empty;
    }
    let mut ranges = ranges
        .iter()
        .map(|range| {
            let start = range.final_start.saturating_sub(context_lines);
            let focus_end = range
                .final_end
                .unwrap_or(range.final_start)
                .min(lines.len() - 1);
            let end = focus_end.saturating_add(context_lines).min(lines.len() - 1);
            (start, end)
        })
        .collect::<Vec<_>>();
    ranges.sort_unstable();

    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }

    let total_lines = merged
        .iter()
        .map(|(start, end)| end - start + 1)
        .sum::<usize>();
    if total_lines > max_context_lines {
        let ranges = merged
            .iter()
            .map(|(start, end)| format!("{}-{}", start + 1, end + 1))
            .collect::<Vec<_>>()
            .join(", ");
        return UpdatedContext::Omitted(format!(
            "Updated anchored context exceeds {max_context_lines} lines. Affected line ranges: {ranges}. Reread the needed range with read_file(include_anchors=true), using start_line and end_line to keep reads bounded."
        ));
    }

    let chunks = merged
        .into_iter()
        .map(|(start, end)| anchored_range(lines, anchors, start, end + 1))
        .collect::<Vec<_>>();
    UpdatedContext::Snippets(chunks.join("\n...\n"))
}
