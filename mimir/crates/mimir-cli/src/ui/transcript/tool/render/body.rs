use cersei_tools::{FileChangeProfile, ToolDisplayKind};
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::{
    state::ToolCall,
    ui::{markdown, text::width::usable_content_width, theme},
};

use super::super::super::formatting::prefixed_line;
use super::super::metadata::{FileReadView, file_change_profile, file_read_path, file_read_view};
use super::diff::{diff_language, diff_output_lines};
use super::file_change::file_change_profile_lines;
use super::layout::{
    TOOL_BODY_PREFIX, TOOL_BODY_RESERVED_COLS, mark_first_tool_body_line, plain_output_lines,
    tool_lead_style,
};
use super::read::read_output_lines;

pub(in crate::ui::transcript::tool) fn tool_output_lines(
    tool: &ToolCall,
    kind: ToolDisplayKind,
    content: &str,
    width: u16,
) -> Vec<Line<'static>> {
    let mut lines = tool_body_render(tool, kind, content).render(content, width);
    mark_first_tool_body_line(&mut lines);
    lines
}

enum ToolBodyRender<'a> {
    Read {
        path: Option<&'a str>,
        view: Option<FileReadView<'a>>,
    },
    FileChangeProfile(&'a FileChangeProfile),
    Diff {
        language: Option<String>,
    },
    Markdown,
    Plain {
        style: Style,
    },
}

impl ToolBodyRender<'_> {
    fn render(&self, content: &str, width: u16) -> Vec<Line<'static>> {
        match self {
            Self::Read { path, view } => read_output_lines(content, *view, *path, width),
            Self::FileChangeProfile(profile) => file_change_profile_lines(profile, width),
            Self::Diff { language } => diff_output_lines(content, language.as_deref(), width),
            Self::Markdown => markdown_output_lines(content, width),
            Self::Plain { style } => plain_output_lines(content, width, *style),
        }
    }
}

fn markdown_output_lines(content: &str, width: u16) -> Vec<Line<'static>> {
    let Some(content_width) = usable_content_width(width, TOOL_BODY_RESERVED_COLS) else {
        return Vec::new();
    };
    let content_width = u16::try_from(content_width).unwrap_or(u16::MAX);
    markdown::render_markdown(content, content_width)
        .into_iter()
        .map(|line| {
            prefixed_line(
                Span::styled(TOOL_BODY_PREFIX, theme::block_border_style()),
                line,
            )
        })
        .collect()
}

fn tool_body_render<'a>(
    tool: &'a ToolCall,
    kind: ToolDisplayKind,
    content: &str,
) -> ToolBodyRender<'a> {
    match kind {
        ToolDisplayKind::FileRead => ToolBodyRender::Read {
            path: file_read_path(tool),
            view: file_read_view(tool),
        },
        ToolDisplayKind::FileChange => file_change_profile(tool).map_or_else(
            || ToolBodyRender::Diff {
                language: diff_language(tool, content),
            },
            ToolBodyRender::FileChangeProfile,
        ),
        ToolDisplayKind::Answer => ToolBodyRender::Markdown,
        ToolDisplayKind::Status => ToolBodyRender::Plain {
            style: tool_lead_style(),
        },
        ToolDisplayKind::Shell => ToolBodyRender::Plain {
            style: theme::shell_output_style(),
        },
        ToolDisplayKind::Agent | ToolDisplayKind::Mcp => ToolBodyRender::Plain {
            style: theme::muted_style(),
        },
        _ => ToolBodyRender::Plain {
            style: theme::body_style(),
        },
    }
}
