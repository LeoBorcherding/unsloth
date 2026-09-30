//! Shared bounded source previews and pagination guidance.

use crate::line_anchors::{self, Anchors};

pub(crate) const MAX_PREVIEW_CHARS: usize = 16 * 1024;
pub(crate) const MAX_PREVIEW_LINES: usize = 240;
pub(crate) const PREVIEW_METADATA_RESERVE: usize = 256;
/// Rows longer than this show their token without content.
pub(crate) const MAX_ROW_CHARS: usize = 2_000;

/// The row for `line`, or its token and length when the line is longer than
/// [`MAX_ROW_CHARS`].
pub(crate) fn bounded_row(token: &str, line: &str) -> String {
    if line.len() > MAX_ROW_CHARS {
        format!(
            "{token} [line of {} chars not shown; the token still names the whole line]",
            line.len()
        )
    } else {
        line_anchors::format_line(token, line)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct UpdatedRange {
    pub(crate) final_start: usize,
    pub(crate) final_end: Option<usize>,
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
            "\nMore lines are available. Next read: read_file({{\"paths\":{paths},\"start_line\":{next_start},\"end_line\":{next_end}}})"
        );
    }
}

/// Render complete source rows within both the line and character budgets.
///
/// A row that cannot fit is represented by a marker. It is never clipped into
/// something that could be mistaken for an editable `Anchor§line`. Rows are
/// issued tokens as they are rendered.
pub(crate) fn bounded_source_preview(
    lines: &[String],
    anchors: Option<&Anchors>,
    start_index: usize,
    end_index: usize,
    max_lines: usize,
    max_chars: usize,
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
        let separator = usize::from(!rendered.is_empty());
        if !rendered.is_empty() && used_chars + separator + line.len() > max_chars {
            // The next page has a fresh budget. Do not consume an unseen row
            // merely because the preceding rows filled this page.
            truncated = true;
            break;
        }
        let anchor = anchors.map(|anchors| anchors.show(index));
        let full = anchor.as_ref().map_or_else(
            || line.clone(),
            |anchor| line_anchors::format_line(anchor, line),
        );
        let row_len = full.len() + separator;
        if used_chars.saturating_add(row_len) <= max_chars {
            used_chars = used_chars.saturating_add(row_len);
            rendered.push(full);
            continue;
        }

        if !rendered.is_empty() {
            // Its token pushed the row over; it leads the next page instead.
            truncated = true;
            break;
        }

        let marker = anchor.map_or_else(
            || format!("[line {} of {} chars not shown]", index + 1, line.len()),
            |anchor| {
                format!(
                    "{anchor} [line {} of {} chars not shown; the token still names the whole line]",
                    index + 1,
                    line.len()
                )
            },
        );
        if marker.len() <= max_chars {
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

/// Inclusive line windows around edited ranges, merged and in file order.
pub(crate) fn updated_windows(
    line_count: usize,
    ranges: &[UpdatedRange],
    context_lines: usize,
) -> Vec<(usize, usize)> {
    let last_line = line_count.saturating_sub(1);
    let mut ranges = ranges
        .iter()
        .map(|range| {
            let start = range.final_start.saturating_sub(context_lines);
            let focus_end = range.final_end.unwrap_or(range.final_start).min(last_line);
            let end = focus_end.saturating_add(context_lines).min(last_line);
            (start.min(end), end)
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
    merged
}

/// Anchored rows of the edited windows, within one preview budget.
pub(crate) fn updated_context(
    lines: &[String],
    anchors: &Anchors,
    windows: &[(usize, usize)],
) -> String {
    let mut remaining_lines = MAX_PREVIEW_LINES;
    let mut remaining_chars = MAX_PREVIEW_CHARS.saturating_sub(128);
    let mut chunks = Vec::new();
    let mut partial = false;
    for &(start, end) in windows {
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
        );
        if preview.lines_returned == 0 {
            partial = true;
            break;
        }
        remaining_lines = remaining_lines.saturating_sub(preview.lines_returned);
        remaining_chars = remaining_chars.saturating_sub(preview.text.len() + 1);
        partial |= preview.truncated || preview.end_index < end + 1;
        chunks.push(preview.text);
        if preview.end_index < end + 1 {
            chunks.push(format!(
                "[Remaining edited range: read_file start_line={}, end_line={}]",
                preview.end_index + 1,
                end + 1
            ));
        }
    }

    let mut output = chunks.join("\n...\n");
    if partial {
        output.push_str(
            "\n...\n[Updated context is partial; read the remaining affected range if needed.]",
        );
    }
    output
}

#[cfg(test)]
mod tests;
