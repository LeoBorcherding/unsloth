//! Shared bounded source previews and pagination guidance.

use std::{path::Path, sync::Arc};

use crate::{ToolContext, line_anchors};

pub(crate) const MAX_PREVIEW_CHARS: usize = 16 * 1024;
pub(crate) const MAX_PREVIEW_LINES: usize = 240;
pub(crate) const PREVIEW_METADATA_RESERVE: usize = 256;

#[derive(Debug, Clone)]
pub(crate) struct UpdatedRange {
    pub(crate) final_start: usize,
    pub(crate) final_end: Option<usize>,
}

pub(crate) enum UpdatedContext {
    Empty,
    Snippets(String),
}

#[derive(Debug)]
pub(crate) struct SourcePreview {
    pub(crate) text: String,
    pub(crate) lines_returned: usize,
    pub(crate) end_index: usize,
    pub(crate) truncated: bool,
}

impl SourcePreview {
    pub(crate) fn append_continuation(
        &self,
        output: &mut String,
        path: &str,
        requested_end: usize,
        include_anchors: bool,
    ) {
        use std::fmt::Write as _;

        if self.end_index >= requested_end {
            return;
        }
        let next_start = self.end_index.saturating_add(1);
        let next_end = self
            .end_index
            .saturating_add(MAX_PREVIEW_LINES)
            .min(requested_end);
        let paths = serde_json::json!([path]);
        let _ = writeln!(
            output,
            "\nMore lines are available. Next read: read_file({{\"paths\":{paths},\"start_line\":{next_start},\"end_line\":{next_end},\"include_anchors\":{include_anchors}}})"
        );
    }
}

pub(crate) fn reconcile(
    ctx: &ToolContext,
    path: &Path,
    lines: &[String],
) -> Result<Arc<[String]>, line_anchors::AnchorStateError> {
    ctx.tool_runtime.reconcile_line_anchors(path, lines)
}

/// Render complete source rows within both the line and character budgets.
///
/// A row that cannot fit is represented by an unanchored inspection marker. It
/// is never clipped into something that could be mistaken for an editable
/// `Anchor§line`.
pub(crate) fn bounded_source_preview(
    lines: &[String],
    anchors: Option<&[String]>,
    start_index: usize,
    end_index: usize,
    max_lines: usize,
    max_chars: usize,
    number_lines: bool,
) -> SourcePreview {
    let start_index = start_index.min(lines.len());
    let end_index = end_index.min(lines.len()).max(start_index);
    let requested_end_index = end_index;
    let mut rendered = Vec::new();
    let mut used_chars: usize = 0;
    let mut truncated = false;

    for (index, line) in lines.iter().enumerate().take(end_index).skip(start_index) {
        if rendered.len() >= max_lines {
            truncated = true;
            break;
        }
        let full = anchors.and_then(|values| values.get(index)).map_or_else(
            || {
                if number_lines {
                    format!("{}:{line}", index + 1)
                } else {
                    line.clone()
                }
            },
            |anchor| line_anchors::format_line(anchor, line),
        );
        let row_len = full.len() + usize::from(!rendered.is_empty());
        if used_chars.saturating_add(row_len) <= max_chars {
            used_chars = used_chars.saturating_add(row_len);
            rendered.push(full);
            continue;
        }

        if !rendered.is_empty() {
            // The next page has a fresh budget. Do not consume an unseen row
            // merely because the preceding rows filled this page.
            truncated = true;
            break;
        }

        let marker = if anchors.is_some() {
            format!(
                "[line {} omitted: too long for an editable anchor; inspection only]",
                index + 1
            )
        } else if number_lines {
            format!(
                "{}: [line too long for bounded preview; inspection only]",
                index + 1
            )
        } else {
            format!(
                "[line {} too long for bounded preview; inspection only]",
                index + 1
            )
        };
        let marker_len = marker.len() + usize::from(!rendered.is_empty());
        if used_chars.saturating_add(marker_len) <= max_chars {
            rendered.push(marker);
        }
        truncated = true;
        break;
    }

    let end_index = start_index.saturating_add(rendered.len()).min(end_index);
    SourcePreview {
        text: rendered.join("\n"),
        lines_returned: rendered.len(),
        end_index,
        truncated: truncated || end_index < requested_end_index,
    }
}

pub(crate) fn resolve_anchor(
    label: &str,
    raw_anchor: &str,
    anchors: &[String],
    lines: &[String],
) -> Result<usize, String> {
    let raw_anchor = raw_anchor
        .strip_prefix('`')
        .and_then(|s| s.strip_suffix('`'))
        .unwrap_or(raw_anchor);
    if !raw_anchor.contains(['§', '\n', '\r']) {
        let mut matches = anchors
            .iter()
            .enumerate()
            .filter(|(_, anchor)| anchor.as_str() == raw_anchor);
        return match (matches.next(), matches.next()) {
            (Some((index, _)), None) => Ok(index),
            _ => Err(format!(
                "{label} token {raw_anchor:?} is missing or ambiguous in this file; use a current anchor from read_file."
            )),
        };
    }
    if raw_anchor.contains(['\n', '\r']) {
        return Err(format!(
            "{label} contains a newline. Use exactly one full Anchor§line from read_file; for a range, put the first line in anchor and the last line in end_anchor."
        ));
    }
    let parsed = line_anchors::parse_raw_anchor(raw_anchor)
        .map_err(|error| format!("{label} is invalid: {error}"))?;
    let Some(index) = anchors.iter().position(|anchor| anchor == &parsed.word) else {
        return Err(format!(
            "{label} \"{}\" not found in the file.",
            parsed.word
        ));
    };
    let actual = &lines[index];
    if parsed.content != *actual {
        return Err(format!(
            "{label} token/content mismatch: \"{}\" exists, but the provided line content does not match the current file. Expected: {:?}, Provided: {:?}. Verify the intended row; do not simply remove its content and retry the same token.",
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

    let mut remaining_lines = max_context_lines.min(MAX_PREVIEW_LINES);
    let mut remaining_chars = MAX_PREVIEW_CHARS.saturating_sub(128);
    let mut chunks = Vec::new();
    let mut partial = false;
    for (start, end) in merged {
        if remaining_lines == 0 || remaining_chars == 0 {
            partial = true;
            break;
        }
        let preview = bounded_source_preview(
            lines,
            Some(anchors),
            start,
            end + 1,
            remaining_lines.saturating_sub(2).max(1),
            remaining_chars,
            false,
        );
        if preview.lines_returned == 0 {
            partial = true;
            break;
        }
        remaining_lines = remaining_lines.saturating_sub(preview.lines_returned);
        remaining_chars = remaining_chars.saturating_sub(preview.text.len() + 1);
        partial |= preview.truncated || preview.end_index < end + 1;
        if preview.end_index < end + 1 {
            chunks.push(format!("[Remaining source range: read_file start_line={}, end_line={}, include_anchors=true]", preview.end_index + 1, end + 1));
        }
        chunks.push(preview.text);
    }

    if chunks.is_empty() {
        return UpdatedContext::Empty;
    }
    let mut output = chunks.join("\n...\n");
    if partial {
        output.push_str(
            "\n...\n[Updated context is partial; read the remaining affected range if needed.]",
        );
    }
    UpdatedContext::Snippets(output)
}

#[cfg(test)]
mod tests;
