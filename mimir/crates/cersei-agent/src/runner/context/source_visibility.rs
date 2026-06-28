use std::collections::HashMap;

use cersei_tools::{FileReadEntry, ToolOutputProfile};
use cersei_types::{Message, ToolResultContent};

use crate::events::{ToolResultCompaction, ToolResultCompactionStage};

use super::super::tool_output;
use super::visibility::{
    ContextVisibility, ContextVisibilityState, OmittedSourceRange, VisibleSourceSpan,
    context_visibility_from_details, file_section_path, sha256_hex, tool_result_content_text,
    write_context_visibility,
};
use super::{CHARS_PER_TOKEN, PERCENT_SCALE};

const SOURCE_CONTEXT_PERCENT: u64 = 6;
const MIN_SOURCE_VISIBLE_CHARS: usize = 64_000;
const MAX_SOURCE_VISIBLE_CHARS: usize = 256_000;
const SMALL_RANGED_READ_CHARS: usize = 32 * 1024;
const SOURCE_PREVIEW_HEAD_LINES: usize = 80;
const SOURCE_PREVIEW_TAIL_LINES: usize = 80;

pub(super) struct SourceVisibilityPolicy {
    visible_chars: usize,
}

impl SourceVisibilityPolicy {
    pub(super) fn new(context_window: u64) -> Self {
        if context_window == 0 {
            return Self {
                visible_chars: usize::MAX,
            };
        }
        let budget = context_window
            .saturating_mul(CHARS_PER_TOKEN)
            .saturating_mul(SOURCE_CONTEXT_PERCENT)
            / PERCENT_SCALE;
        let visible_chars = usize::try_from(budget)
            .unwrap_or(usize::MAX)
            .clamp(MIN_SOURCE_VISIBLE_CHARS, MAX_SOURCE_VISIBLE_CHARS);
        Self { visible_chars }
    }

    pub(super) fn apply_source_visibility(
        &self,
        messages: &mut [Message],
    ) -> Vec<ToolResultCompaction> {
        messages
            .iter_mut()
            .filter_map(|message| self.apply_source_visibility_to_message(message))
            .collect()
    }

    fn apply_source_visibility_to_message(
        &self,
        message: &mut Message,
    ) -> Option<ToolResultCompaction> {
        let Message::ToolResult(tool_result) = message else {
            return None;
        };
        if tool_result.tool_name != cersei_tools::tool_names::READ_FILE || tool_result.is_error {
            return None;
        }
        let Some(ToolOutputProfile::FileRead(profile)) =
            ToolOutputProfile::from_details(&tool_result.details)
        else {
            return None;
        };

        let text = tool_result_content_text(&tool_result.content);
        if sha256_hex(text.as_bytes()) != profile.content_fingerprint {
            if context_visibility_from_details(&tool_result.details)
                .is_none_or(|visibility| visibility.state == ContextVisibilityState::Full)
            {
                write_context_visibility(
                    &mut tool_result.details,
                    preview_source_visibility(&profile, &text),
                );
            }
            return None;
        }
        if text.len() <= self.visible_chars || is_small_ranged_read(&profile, text.len()) {
            write_context_visibility(
                &mut tool_result.details,
                full_source_visibility(&profile, &text),
            );
            return None;
        }

        let preview = source_preview(&profile, &text);
        let original_len = text.len();
        let preview_len = preview.content.len();
        if preview_len >= original_len {
            write_context_visibility(
                &mut tool_result.details,
                full_source_visibility(&profile, &text),
            );
            return None;
        }

        tool_result.content = ToolResultContent::Text(preview.content);
        write_context_visibility(&mut tool_result.details, preview.visibility);
        tool_output::log_tool_result_compaction(
            &tool_result.tool_name,
            original_len,
            preview_len,
            "source-preview-cap",
            "file_read",
        );
        Some(
            ToolResultCompaction::new(
                ToolResultCompactionStage::ContextFrame,
                &tool_result.tool_name,
                original_len,
                preview_len,
                "source-preview-cap",
                "file_read",
            )
            .with_tool_call_id(&tool_result.tool_call_id),
        )
    }
}

fn is_small_ranged_read(profile: &cersei_tools::FileReadProfile, size: usize) -> bool {
    size <= SMALL_RANGED_READ_CHARS
        && profile
            .files
            .iter()
            .any(|file| file.requested_start_line.is_some() || file.requested_end_line.is_some())
}

pub(super) fn full_source_visibility(
    profile: &cersei_tools::FileReadProfile,
    visible_text: &str,
) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Full,
        source_spans: profile.files.iter().map(visible_span_from_entry).collect(),
        anchors_available: profile.includes_anchors(),
        content_fingerprint: Some(profile.content_fingerprint.clone()),
        visible_fingerprint: Some(sha256_hex(visible_text.as_bytes())),
        omitted_ranges: Vec::new(),
    }
}

pub(super) fn hidden_source_visibility(profile: &ToolOutputProfile) -> ContextVisibility {
    match profile {
        ToolOutputProfile::FileRead(profile) => ContextVisibility {
            state: ContextVisibilityState::Hidden,
            source_spans: Vec::new(),
            anchors_available: false,
            content_fingerprint: Some(profile.content_fingerprint.clone()),
            visible_fingerprint: None,
            omitted_ranges: profile.files.iter().map(omitted_range_from_entry).collect(),
        },
        ToolOutputProfile::FileChange(_)
        | ToolOutputProfile::Retrieval(_)
        | ToolOutputProfile::Generic => ContextVisibility {
            state: ContextVisibilityState::Hidden,
            source_spans: Vec::new(),
            anchors_available: false,
            content_fingerprint: None,
            visible_fingerprint: None,
            omitted_ranges: Vec::new(),
        },
    }
}

struct SourcePreview {
    content: String,
    visibility: ContextVisibility,
}

fn source_preview(profile: &cersei_tools::FileReadProfile, content: &str) -> SourcePreview {
    let lines = content.lines().collect::<Vec<_>>();
    let total_lines = lines.len();
    let head_end = SOURCE_PREVIEW_HEAD_LINES.min(total_lines);
    let tail_start = total_lines
        .saturating_sub(SOURCE_PREVIEW_TAIL_LINES)
        .max(head_end);
    let omitted = tail_start.saturating_sub(head_end);

    let mut preview = lines[..head_end].join("\n");
    if omitted > 0 {
        if !preview.is_empty() {
            preview.push_str("\n\n");
        }
        preview.push_str(&source_reread_instructions(profile, omitted));
        let tail = lines[tail_start..].join("\n");
        if !tail.is_empty() {
            preview.push_str("\n\n");
            preview.push_str(&tail);
        }
    }

    SourcePreview {
        visibility: preview_visibility(
            profile,
            &lines,
            &[(0, head_end), (tail_start, total_lines)],
            &preview,
        ),
        content: preview,
    }
}

pub(super) fn preview_source_visibility(
    profile: &cersei_tools::FileReadProfile,
    visible_content: &str,
) -> ContextVisibility {
    let lines = visible_content.lines().collect::<Vec<_>>();
    preview_visibility(profile, &lines, &[(0, lines.len())], visible_content)
}

fn preview_visibility(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
    retained_ranges: &[(usize, usize)],
    visible_content: &str,
) -> ContextVisibility {
    let source_spans = retained_source_spans(profile, lines, retained_ranges);
    ContextVisibility {
        state: ContextVisibilityState::Preview,
        anchors_available: source_spans.iter().any(|span| span.anchors_available),
        content_fingerprint: Some(profile.content_fingerprint.clone()),
        visible_fingerprint: Some(sha256_hex(visible_content.as_bytes())),
        omitted_ranges: omitted_ranges_from_visible_spans(profile, &source_spans),
        source_spans,
    }
}

fn source_reread_instructions(profile: &cersei_tools::FileReadProfile, omitted: usize) -> String {
    let hints = profile
        .files
        .iter()
        .map(reread_hint)
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "[... {omitted} source lines omitted for context. Rerun read_file for the exact needed range: {hints} ...]"
    )
}

fn reread_hint(file: &FileReadEntry) -> String {
    let start = file.start_line.or(file.requested_start_line).unwrap_or(1);
    let end = file
        .end_line
        .or(file.requested_end_line)
        .unwrap_or(file.total_lines);
    if file.include_anchors {
        format!(
            "{{\"paths\":[\"{}\"],\"start_line\":{start},\"end_line\":{end},\"include_anchors\":true}}",
            file.path
        )
    } else {
        format!(
            "{{\"paths\":[\"{}\"],\"start_line\":{start},\"end_line\":{end}}}",
            file.path
        )
    }
}

fn visible_span_from_entry(file: &FileReadEntry) -> VisibleSourceSpan {
    visible_span(file, file.start_line, file.end_line, file.include_anchors)
}

#[derive(Debug, Clone)]
struct SourceLineContext {
    path: String,
    line: u64,
    anchors_available: bool,
    content_fingerprint: String,
}

fn retained_source_spans(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
    retained_ranges: &[(usize, usize)],
) -> Vec<VisibleSourceSpan> {
    let contexts = source_line_contexts(profile, lines);
    let mut spans = Vec::<VisibleSourceSpan>::new();
    for &(start, end) in retained_ranges {
        for context in contexts
            .iter()
            .skip(start)
            .take(end.saturating_sub(start))
            .flatten()
        {
            if let Some(last) = spans.last_mut()
                && last.path == context.path
                && last.anchors_available == context.anchors_available
                && last.content_fingerprint == context.content_fingerprint
                && last
                    .end_line
                    .is_some_and(|line| line.saturating_add(1) == context.line)
            {
                last.end_line = Some(context.line);
                continue;
            }
            spans.push(VisibleSourceSpan {
                path: context.path.clone(),
                start_line: Some(context.line),
                end_line: Some(context.line),
                anchors_available: context.anchors_available,
                content_fingerprint: context.content_fingerprint.clone(),
            });
        }
    }
    spans
}

fn source_line_contexts(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
) -> Vec<Option<SourceLineContext>> {
    let files_by_path = profile
        .files
        .iter()
        .map(|file| (file.path.as_str(), file))
        .collect::<HashMap<_, _>>();
    let has_section_headers = lines.iter().any(|line| file_section_path(line).is_some());
    let mut current_file = (!has_section_headers && profile.files.len() == 1)
        .then(|| profile.files.first())
        .flatten();
    let mut next_line = current_file.and_then(|file| file.start_line).unwrap_or(1);
    let mut contexts = Vec::with_capacity(lines.len());

    for line in lines {
        if let Some(path) = file_section_path(line) {
            current_file = files_by_path.get(path).copied();
            next_line = current_file.and_then(|file| file.start_line).unwrap_or(1);
            contexts.push(None);
            continue;
        }
        if line.starts_with("[File Hash:") || line.starts_with("[Lines:") {
            contexts.push(None);
            continue;
        }
        let Some(file) = current_file else {
            contexts.push(None);
            continue;
        };
        contexts.push(Some(SourceLineContext {
            path: file.path.clone(),
            line: next_line,
            anchors_available: file.include_anchors,
            content_fingerprint: file.content_fingerprint.clone(),
        }));
        next_line = next_line.saturating_add(1);
    }

    contexts
}

fn omitted_ranges_from_visible_spans(
    profile: &cersei_tools::FileReadProfile,
    visible_spans: &[VisibleSourceSpan],
) -> Vec<OmittedSourceRange> {
    let mut omitted = Vec::new();
    for file in &profile.files {
        let (Some(start), Some(end)) = (file.start_line, file.end_line) else {
            omitted.push(omitted_range_from_entry(file));
            continue;
        };
        let mut cursor = start;
        let mut spans = visible_spans
            .iter()
            .filter(|span| span.path == file.path)
            .filter_map(|span| Some((span.start_line?, span.end_line?)))
            .collect::<Vec<_>>();
        spans.sort_unstable();
        for (span_start, span_end) in spans {
            if cursor < span_start {
                omitted.push(OmittedSourceRange {
                    path: file.path.clone(),
                    start_line: Some(cursor),
                    end_line: Some(span_start.saturating_sub(1)),
                });
            }
            cursor = cursor.max(span_end.saturating_add(1));
        }
        if cursor <= end {
            omitted.push(OmittedSourceRange {
                path: file.path.clone(),
                start_line: Some(cursor),
                end_line: Some(end),
            });
        }
    }
    omitted
}

fn visible_span(
    file: &FileReadEntry,
    start_line: Option<u64>,
    end_line: Option<u64>,
    anchors_available: bool,
) -> VisibleSourceSpan {
    VisibleSourceSpan {
        path: file.path.clone(),
        start_line,
        end_line,
        anchors_available,
        content_fingerprint: file.content_fingerprint.clone(),
    }
}

fn omitted_range_from_entry(file: &FileReadEntry) -> OmittedSourceRange {
    OmittedSourceRange {
        path: file.path.clone(),
        start_line: file.start_line,
        end_line: file.end_line,
    }
}
