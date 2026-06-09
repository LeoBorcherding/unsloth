use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::state::{ToolCall, ToolStatus};

use super::super::{
    markdown,
    text::{
        width::usable_content_width,
        wrap::{self, WrapOptions},
    },
    theme,
};

const USER_MARKER: &str = "> ";
const ASSISTANT_MARKER: &str = "• ";
const ASSISTANT_CONTINUATION_MARKER: &str = "  ";
const THINKING_HEADER_PREFIX: &str = "• ";
const TOOL_HEADER_PREFIX: &str = "● ";
const TOOL_LEAD_PREFIX: &str = "  ";
const TOOL_BODY_PREFIX: &str = "  │ ";
const TOOL_FOOTER_PREFIX: &str = "  └ ";
const TOOL_LEAD_RESERVED_COLS: u16 = 2;
const TOOL_BODY_RESERVED_COLS: u16 = 4;
const TAB_REPLACEMENT: &str = "    ";

pub(super) enum TranscriptCell<'a> {
    User { content: &'a str },
    Assistant { content: &'a str, show_marker: bool },
    System { content: &'a str },
    Tool(&'a ToolCall),
    Thinking { content: &'a str },
}

impl TranscriptCell<'_> {
    pub(super) fn display_lines(&self, width: u16) -> Vec<Line<'static>> {
        match self {
            Self::User { content } => user_message_lines(content, width),
            Self::Assistant {
                content,
                show_marker,
            } => assistant_message_lines(content, width, *show_marker),
            Self::System { content } => system_message_lines(content, width),
            Self::Tool(tool) => tool_lines(tool, width),
            Self::Thinking { content } => thinking_lines(content, width),
        }
    }
}

fn user_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(">", theme::user_marker_style()))];
    };

    let lines = markdown::render_markdown(content, usize_to_u16_saturating(content_width));
    if lines.is_empty() {
        return vec![Line::from(Span::styled(">", theme::user_marker_style()))];
    }

    lines
        .into_iter()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                Span::styled(USER_MARKER, theme::user_marker_style())
            } else {
                Span::raw("  ")
            };
            prefixed_line(prefix, line)
        })
        .collect()
}

fn assistant_message_lines(content: &str, width: u16, show_marker: bool) -> Vec<Line<'static>> {
    if content.is_empty() {
        return Vec::new();
    }

    let Some(content_width) = usable_content_width(width, 2) else {
        return vec![Line::from(Span::styled(
            "•",
            theme::assistant_marker_style(),
        ))];
    };
    let mut output = Vec::new();
    for (source_index, line) in
        markdown::render_markdown(content, usize_to_u16_saturating(content_width))
            .into_iter()
            .enumerate()
    {
        let continuation_indent = wrap::leading_whitespace(&line);
        let wrapped = wrap::adaptive_wrap_line(
            &line,
            &WrapOptions::new(content_width).subsequent_indent(continuation_indent),
        );
        for (wrapped_index, wrapped_line) in wrapped.into_iter().enumerate() {
            let prefix = if show_marker && source_index == 0 && wrapped_index == 0 {
                Span::styled(ASSISTANT_MARKER, theme::assistant_marker_style())
            } else {
                Span::raw(ASSISTANT_CONTINUATION_MARKER)
            };
            output.push(prefixed_line(prefix, wrapped_line));
        }
    }
    output
}

fn system_message_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, 2) else {
        return Vec::new();
    };
    markdown::render_markdown(content, usize_to_u16_saturating(content_width))
        .into_iter()
        .map(|line| prefixed_line(Span::styled("• ", theme::system_marker_style()), line))
        .collect()
}

fn prefixed_line(prefix: Span<'static>, mut line: Line<'static>) -> Line<'static> {
    let mut spans = vec![prefix];
    spans.append(&mut line.spans);
    Line::from(spans).style(theme::body_style())
}

fn usize_to_u16_saturating(value: usize) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolKind {
    Shell,
    FileOpen,
    FileChange,
    FileSearch,
    Web,
    Generic,
}

fn thinking_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    if content.trim().is_empty() {
        return Vec::new();
    }

    let mut lines = vec![Line::from(vec![
        Span::styled(THINKING_HEADER_PREFIX, theme::block_border_style()),
        Span::styled("thinking", theme::thinking_header_style()),
    ])];
    lines.extend(block_body_lines(content, width, |_| {
        theme::thinking_body_style()
    }));
    lines
}

fn tool_lines(tool: &ToolCall, width: u16) -> Vec<Line<'static>> {
    let kind = classify_tool_kind(&tool.name);
    let mut lines = tool_header_lines(tool, kind, width);

    if let Some(lead) = tool_body_lead(tool, kind) {
        lines.extend(tool_lead_lines(&lead, width));
    }

    if let Some(preview) = tool.output_preview().filter(|preview| !preview.is_empty()) {
        lines.extend(block_body_lines(&preview, width, |line| {
            tool_preview_style(kind, line)
        }));
    }

    if tool.output_is_truncated() {
        lines.push(tool_truncation_line());
    }
    lines
}

fn tool_header_lines(tool: &ToolCall, kind: ToolKind, width: u16) -> Vec<Line<'static>> {
    let heading = tool_heading(tool, kind);
    let mut spans = vec![Span::styled(
        TOOL_HEADER_PREFIX,
        tool_status_style(tool.status),
    )];
    spans.push(Span::styled(heading.title, tool_title_style(tool.status)));

    if let Some(summary) = heading.inline_summary {
        spans.push(Span::styled(":  ", theme::muted_style()));
        spans.push(Span::styled(summary, theme::body_style()));
    }

    wrap::adaptive_wrap_line(
        &Line::from(spans),
        &WrapOptions::new(usize::from(width.max(1)))
            .subsequent_indent(ASSISTANT_CONTINUATION_MARKER),
    )
}

fn tool_lead_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_LEAD_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::raw(TOOL_LEAD_PREFIX)));
            continue;
        }

        let wrapped = wrap::adaptive_wrap_line(
            &Line::from(Span::styled(normalized, theme::body_style())),
            &WrapOptions::new(content_width)
                .subsequent_indent(tool_body_continuation_indent(source_line)),
        );
        for wrapped_line in wrapped {
            lines.push(prefixed_line(Span::raw(TOOL_LEAD_PREFIX), wrapped_line));
        }
    }
    lines
}

fn block_body_lines<F>(content: &str, width: u16, style_for_line: F) -> Vec<Line<'static>>
where
    F: Fn(&str) -> Style,
{
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };

    let mut lines = Vec::new();
    for source_line in content.lines() {
        let normalized = normalize_tool_output_line(source_line);
        if normalized.is_empty() {
            lines.push(Line::from(Span::styled(
                TOOL_BODY_PREFIX,
                theme::block_border_style(),
            )));
            continue;
        }

        let wrapped = wrap::adaptive_wrap_line(
            &Line::from(Span::styled(
                normalized.clone(),
                style_for_line(&normalized),
            )),
            &WrapOptions::new(content_width)
                .subsequent_indent(tool_body_continuation_indent(&normalized)),
        );
        for wrapped_line in wrapped {
            lines.push(prefixed_line(
                Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
                wrapped_line,
            ));
        }
    }
    lines
}

fn normalize_tool_output_line(line: &str) -> String {
    line.replace('\t', TAB_REPLACEMENT)
}

fn tool_body_continuation_indent(line: &str) -> String {
    let normalized = normalize_tool_output_line(line);
    let gutter_width = numbered_line_gutter_width(&normalized)
        .unwrap_or_else(|| leading_ascii_space_width(&normalized));
    " ".repeat(gutter_width)
}

fn numbered_line_gutter_width(line: &str) -> Option<usize> {
    let mut width = leading_ascii_space_width(line);
    let mut chars = line[width..].chars().peekable();
    let mut digit_count = 0usize;
    while chars.peek().is_some_and(char::is_ascii_digit) {
        chars.next();
        digit_count = digit_count.saturating_add(1);
        width = width.saturating_add(1);
    }

    let mut separator_width = 0usize;
    while chars.peek().is_some_and(|ch| *ch == ' ') {
        chars.next();
        separator_width = separator_width.saturating_add(1);
        width = width.saturating_add(1);
    }

    (digit_count > 0 && separator_width >= 2).then_some(width)
}

fn leading_ascii_space_width(line: &str) -> usize {
    line.bytes().take_while(|byte| *byte == b' ').count()
}

fn tool_truncation_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(TOOL_FOOTER_PREFIX, theme::block_border_style()),
        Span::styled("ctrl+t to see the full output", theme::muted_style()),
    ])
}

fn classify_tool_kind(name: &str) -> ToolKind {
    match name.to_ascii_lowercase().as_str() {
        "bash" | "powershell" => ToolKind::Shell,
        "read" => ToolKind::FileOpen,
        "applypatch" | "apply_patch" | "edit" | "write" | "notebookedit" => ToolKind::FileChange,
        "grep" | "glob" | "codesearch" | "toolsearch" => ToolKind::FileSearch,
        "websearch" | "webfetch" | "exasearch" => ToolKind::Web,
        _ => ToolKind::Generic,
    }
}

fn tool_status_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running => theme::running_style(),
        ToolStatus::Done => theme::tool_name_style(),
        ToolStatus::Error => theme::error_style(),
    }
}

fn tool_title_style(status: ToolStatus) -> Style {
    match status {
        ToolStatus::Running | ToolStatus::Error => tool_status_style(status),
        ToolStatus::Done => theme::tool_name_style(),
    }
}

fn tool_preview_style(kind: ToolKind, line: &str) -> Style {
    let trimmed = line.trim_start();
    if trimmed.starts_with('+') && !trimmed.starts_with("+++") {
        return Style::default().fg(theme::GREEN);
    }
    if trimmed.starts_with('-') && !trimmed.starts_with("---") {
        return Style::default().fg(theme::RED);
    }
    if trimmed.starts_with("@@") {
        return Style::default().fg(theme::CYAN);
    }
    if trimmed.starts_with("diff ")
        || trimmed.starts_with("index ")
        || trimmed.starts_with("+++")
        || trimmed.starts_with("---")
    {
        return theme::muted_style();
    }

    match kind {
        ToolKind::Shell
        | ToolKind::FileOpen
        | ToolKind::FileChange
        | ToolKind::FileSearch
        | ToolKind::Web
        | ToolKind::Generic => theme::body_style(),
    }
}

struct ToolHeading {
    title: String,
    inline_summary: Option<String>,
}

fn tool_heading(tool: &ToolCall, kind: ToolKind) -> ToolHeading {
    let summary = non_empty_summary(tool);
    match kind {
        ToolKind::Shell | ToolKind::Generic | ToolKind::Web => ToolHeading {
            title: tool.name.clone(),
            inline_summary: summary,
        },
        ToolKind::FileOpen => ToolHeading {
            title: "Opened file".to_string(),
            inline_summary: None,
        },
        ToolKind::FileChange => ToolHeading {
            title: file_change_title(&tool.name).to_string(),
            inline_summary: None,
        },
        ToolKind::FileSearch => ToolHeading {
            title: summary.as_deref().map_or_else(
                || "Found files".to_string(),
                |summary| format!("Found \"{summary}\""),
            ),
            inline_summary: None,
        },
    }
}

fn tool_body_lead(tool: &ToolCall, kind: ToolKind) -> Option<String> {
    match kind {
        ToolKind::FileOpen | ToolKind::FileChange => non_empty_summary(tool),
        ToolKind::Shell | ToolKind::FileSearch | ToolKind::Web | ToolKind::Generic => None,
    }
}

fn non_empty_summary(tool: &ToolCall) -> Option<String> {
    if tool.input_summary.is_empty() {
        None
    } else {
        Some(tool.input_summary.clone())
    }
}

fn file_change_title(name: &str) -> &'static str {
    match name.to_ascii_lowercase().as_str() {
        "write" => "Wrote file",
        "applypatch" | "apply_patch" => "Applied patch",
        _ => "Edited file",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn assistant_message_uses_single_bullet() {
        let lines = assistant_message_lines("first\nsecond", 40, true);
        let bullet_count = lines
            .iter()
            .map(line_text)
            .filter(|line| line.starts_with('•'))
            .count();

        assert_eq!(bullet_count, 1);
    }

    #[test]
    fn user_message_uses_green_marker_without_background() {
        let lines = user_message_lines("hello", 40);

        assert_eq!(lines.len(), 1);
        assert_eq!(line_text(&lines[0]), "> hello");
        assert_eq!(lines[0].style.bg, None);
        assert_eq!(lines[0].spans[0].style.fg, Some(theme::GREEN));
        assert_eq!(lines[0].spans[0].style.bg, None);
    }

    #[test]
    fn assistant_wrapped_continuation_keeps_indent() {
        let lines =
            assistant_message_lines("- parent\n  - indented item text that wraps", 20, true);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.starts_with("    ")));
    }

    #[test]
    fn thinking_renders_streamed_content() {
        let lines = thinking_lines("checking the plan\nthen editing", 80);
        let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

        assert_eq!(rendered[0], "• thinking");
        assert!(
            rendered
                .iter()
                .any(|line| line.contains("checking the plan"))
        );
        assert!(rendered.iter().any(|line| line.contains("then editing")));
        assert_eq!(lines[1].spans[1].style.fg, Some(theme::COMMENT));
    }

    #[test]
    fn tool_status_block_uses_mimir_header_and_body() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Bash".to_string(),
            input_summary: "cargo test".to_string(),
            status: ToolStatus::Done,
            output_full: Some("ok".to_string()),
            duration_ms: Some(12),
        };

        let rendered = tool_lines(&tool, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Bash:  cargo test");
        assert_eq!(rendered[1], "  │ ok");
        assert!(!rendered[0].contains('✓'));
        assert!(!rendered[0].contains("12ms"));
    }

    #[test]
    fn shell_output_renders_as_body_preview_lines() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Bash".to_string(),
            input_summary: String::new(),
            status: ToolStatus::Done,
            output_full: Some("running\nok".to_string()),
            duration_ms: None,
        };

        let rendered = tool_lines(&tool, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.contains(&"  │ running".to_string()));
        assert!(rendered.contains(&"  │ ok".to_string()));
    }

    #[test]
    fn file_open_uses_plain_metadata_lead() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input_summary: "README.md".to_string(),
            status: ToolStatus::Done,
            output_full: Some("1  # Cersei".to_string()),
            duration_ms: None,
        };

        let rendered = tool_lines(&tool, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[0], "● Opened file");
        assert_eq!(rendered[1], "  README.md");
        assert_eq!(rendered[2], "  │ 1  # Cersei");
    }

    #[test]
    fn tool_preview_expands_tabs() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input_summary: "README.md".to_string(),
            status: ToolStatus::Done,
            output_full: Some("1\t# Cersei".to_string()),
            duration_ms: None,
        };

        let rendered = tool_lines(&tool, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(rendered.iter().any(|line| line.contains("1    #")));
        assert!(!rendered.iter().any(|line| line.contains("1#")));
    }

    #[test]
    fn numbered_tool_preview_wraps_under_content_column() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Read".to_string(),
            input_summary: "src/lib.rs".to_string(),
            status: ToolStatus::Done,
            output_full: Some("7  a very long line that wraps cleanly".to_string()),
            duration_ms: None,
        };

        let rendered = tool_lines(&tool, 24)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert_eq!(rendered[2], "  │ 7  a very long");
        assert_eq!(rendered[3], "  │    line that wraps");
        assert_eq!(rendered[4], "  │    cleanly");
    }

    #[test]
    fn file_diff_like_output_uses_addition_and_deletion_styles() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Edit".to_string(),
            input_summary: "src/main.rs".to_string(),
            status: ToolStatus::Done,
            output_full: Some("+added\n-removed".to_string()),
            duration_ms: None,
        };

        let lines = tool_lines(&tool, 80);
        let added = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .find(|span| span.content.contains("+added"))
            .expect("addition line should render");
        let removed = lines
            .iter()
            .flat_map(|line| line.spans.iter())
            .find(|span| span.content.contains("-removed"))
            .expect("deletion line should render");

        assert_eq!(added.style.fg, Some(theme::GREEN));
        assert_eq!(removed.style.fg, Some(theme::RED));
    }

    #[test]
    fn generic_tool_uses_fallback_kind_style() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Config".to_string(),
            input_summary: String::new(),
            status: ToolStatus::Done,
            output_full: None,
            duration_ms: None,
        };

        let lines = tool_lines(&tool, 80);

        assert_eq!(classify_tool_kind(&tool.name), ToolKind::Generic);
        assert_eq!(lines[0].spans[1].style.fg, Some(theme::CYAN));
    }

    #[test]
    fn truncated_tool_preview_gets_footer_line() {
        let tool = ToolCall {
            id: "tool-1".to_string(),
            name: "Bash".to_string(),
            input_summary: String::new(),
            status: ToolStatus::Done,
            output_full: Some("x".repeat(crate::state::TOOL_OUTPUT_PREVIEW_CHARS + 1)),
            duration_ms: None,
        };

        let rendered = tool_lines(&tool, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();

        assert!(
            rendered
                .iter()
                .any(|line| line.contains("ctrl+t to see the full output"))
        );
    }
}
