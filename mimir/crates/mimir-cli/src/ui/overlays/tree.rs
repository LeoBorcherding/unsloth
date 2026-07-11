use std::ops::Range;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::TreeOverlay;

use super::super::{
    layout::pad_to_width,
    text::width::truncate_to_width_with_ellipsis,
    theme::{
        accent_color, error_color, info_color, info_highlight_color, link_color, modal_bg,
        subtle_color, success_color, text_color, warning_color,
    },
};
use super::shell::{
    DialogLayout, dialog_layout, empty_list_line, render_dialog_header, render_modal_frame,
    render_selectable_list, selected_row_style,
};

const TREE_DIALOG_WIDTH: u16 = 92;
const TREE_DIALOG_HEIGHT: u16 = 21;
const TREE_VISIBLE_ROWS: u16 = 14;
const TREE_HEADER_LABEL: &str = "Session Tree";

pub(super) fn render_tree_overlay(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let layout = tree_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(TREE_HEADER_LABEL, layout.header, buf);
    render_tree_list(tree, layout.list, buf);
    render_tree_panel(layout.input, buf);
    render_footer(tree, layout.footer, buf);
}

fn tree_dialog_layout(area: Rect) -> DialogLayout {
    dialog_layout(
        area,
        TREE_DIALOG_WIDTH,
        TREE_DIALOG_HEIGHT,
        TREE_VISIBLE_ROWS,
    )
}

fn render_tree_list(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let lines = if let Some(error) = tree.error.as_deref() {
        vec![Line::from(Span::styled(
            pad_to_width(error.to_string(), area.width),
            Style::default().fg(error_color()).bg(modal_bg()),
        ))]
    } else if tree.is_loading() {
        vec![empty_list_line("Loading session tree...", area.width)]
    } else if tree.visible_len() == 0 {
        vec![empty_list_line("No entries in this session", area.width)]
    } else {
        let window = tree_visible_window(tree.selected, tree.visible_len(), area.height);
        window
            .clone()
            .filter_map(|index| {
                tree.visible_row(index)
                    .map(|row| tree_row_line(tree, index, row, area.width))
            })
            .collect::<Vec<_>>()
    };

    render_selectable_list(
        lines,
        selected_tree_row(tree, area.height),
        "",
        area,
        Style::default().fg(text_color()).bg(modal_bg()),
        selected_row_style().fg(accent_color()),
        buf,
    );
}

fn selected_tree_row(tree: &TreeOverlay, visible_height: u16) -> Option<usize> {
    if tree.error.is_some() || tree.is_loading() || tree.visible_len() == 0 {
        return None;
    }
    let window = tree_visible_window(tree.selected, tree.visible_len(), visible_height);
    Some(tree.selected.saturating_sub(window.start))
}

fn tree_visible_window(selected: usize, len: usize, visible_height: u16) -> Range<usize> {
    if len == 0 || visible_height == 0 {
        return 0..0;
    }
    let visible_height = usize::from(visible_height).min(len);
    let half = visible_height / 2;
    let start = selected
        .saturating_sub(half)
        .min(len.saturating_sub(visible_height));
    start..start.saturating_add(visible_height)
}

fn render_tree_panel(area: Rect, buf: &mut Buffer) {
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    Paragraph::new(Span::styled(
        "Enter opens inline actions",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(area, buf);
}

fn render_footer(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let help = if tree.is_loading() {
        "loading"
    } else if tree.error.is_some() {
        "esc close"
    } else {
        "up/down move · left/right fold · enter actions · esc close"
    };
    Paragraph::new(Span::styled(
        help,
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(area, buf);
}

fn tree_row_line(
    tree: &TreeOverlay,
    visible_index: usize,
    row: &cersei_memory::SessionTreeRow,
    row_width: u16,
) -> Line<'static> {
    let mut spans = Vec::new();
    let mut used_width = 0usize;
    push_span(
        &mut spans,
        selected_marker(tree, visible_index),
        selected_marker_style(tree, visible_index),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );
    push_span(
        &mut spans,
        tree.visible_prefix(visible_index),
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );
    push_span(
        &mut spans,
        row_label(tree, row),
        Style::default()
            .fg(kind_color(row.kind))
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(subtle_color()).bg(modal_bg()),
        &mut used_width,
    );

    let remaining = usize::from(row_width).saturating_sub(used_width);
    let snippet = truncate_to_width_with_ellipsis(&row.snippet, remaining);
    push_span(
        &mut spans,
        snippet,
        Style::default().fg(text_color()).bg(modal_bg()),
        &mut used_width,
    );
    if used_width < usize::from(row_width) {
        push_span(
            &mut spans,
            " ".repeat(usize::from(row_width) - used_width),
            Style::default().fg(text_color()).bg(modal_bg()),
            &mut used_width,
        );
    }
    Line::from(spans)
}

fn push_span(
    spans: &mut Vec<Span<'static>>,
    content: impl Into<String>,
    style: Style,
    used_width: &mut usize,
) {
    let content = content.into();
    *used_width += usize::from(content.as_str().cell_width());
    spans.push(Span::styled(content, style));
}

fn selected_marker(tree: &TreeOverlay, visible_index: usize) -> &'static str {
    if tree.selected == visible_index {
        "›"
    } else {
        " "
    }
}

fn selected_marker_style(tree: &TreeOverlay, visible_index: usize) -> Style {
    let color = if tree.selected == visible_index {
        accent_color()
    } else {
        subtle_color()
    };
    Style::default().fg(color).bg(modal_bg())
}

fn row_label(tree: &TreeOverlay, row: &cersei_memory::SessionTreeRow) -> String {
    match row.kind {
        cersei_memory::SessionTreeRowKind::User => "user:".to_string(),
        cersei_memory::SessionTreeRowKind::Assistant => tree.tool_name(&row.entry_id).map_or_else(
            || "assistant:".to_string(),
            |tool_name| format!("[{tool_name}]:"),
        ),
        cersei_memory::SessionTreeRowKind::Tool => {
            format!("[{}]:", tree.tool_name(&row.entry_id).unwrap_or("tool"))
        }
        cersei_memory::SessionTreeRowKind::System => "[system]:".to_string(),
        cersei_memory::SessionTreeRowKind::Compaction => "[compact]:".to_string(),
        cersei_memory::SessionTreeRowKind::BranchSummary => "[branch summary]:".to_string(),
    }
}

fn kind_color(kind: cersei_memory::SessionTreeRowKind) -> Color {
    match kind {
        cersei_memory::SessionTreeRowKind::User => success_color(),
        cersei_memory::SessionTreeRowKind::Assistant => info_highlight_color(),
        cersei_memory::SessionTreeRowKind::Tool => link_color(),
        cersei_memory::SessionTreeRowKind::System => warning_color(),
        cersei_memory::SessionTreeRowKind::Compaction => info_color(),
        cersei_memory::SessionTreeRowKind::BranchSummary => accent_color(),
    }
}

#[cfg(test)]
mod tests {
    use cersei_memory::{
        SessionCompaction, SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeSnapshot,
    };
    use cersei_types::{ContentBlock, Message};

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>()
    }

    fn tree_from(transcript: &SessionTranscript, target: &SessionLeafTarget) -> TreeOverlay {
        let snapshot = SessionTreeSnapshot::from_transcript(
            "test-session".to_string(),
            0,
            transcript,
            target.clone(),
        )
        .expect("test transcript should produce tree snapshot");
        TreeOverlay::from_snapshot(&snapshot)
    }

    #[test]
    fn tree_visible_window_tracks_selected_row() {
        assert_eq!(tree_visible_window(0, 20, 5), 0..5);
        assert_eq!(tree_visible_window(10, 20, 5), 8..13);
        assert_eq!(tree_visible_window(19, 20, 5), 15..20);
        assert_eq!(tree_visible_window(2, 3, 10), 0..3);
        assert_eq!(tree_visible_window(0, 0, 5), 0..0);
    }
    #[test]
    fn tree_row_shows_connector_and_selected_marker() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "root".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("root"),
                ),
                SessionEntry::new_message(
                    "active-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::user("hello branch"),
                ),
                SessionEntry::new_message(
                    "active-assistant".to_string(),
                    Some("active-user".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::assistant("single child"),
                ),
                SessionEntry::new_message(
                    "side-user".to_string(),
                    Some("root".to_string()),
                    "2026-06-24T12:00:03.000Z".to_string(),
                    Message::user("side branch"),
                ),
                SessionEntry::new_message(
                    "side-assistant".to_string(),
                    Some("side-user".to_string()),
                    "2026-06-24T12:00:04.000Z".to_string(),
                    Message::assistant("hidden until opened"),
                ),
            ],
            path: None,
        };
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("active-assistant".to_string()),
        );

        let selected = tree_row_line(&tree, tree.selected, tree.selected_row().unwrap(), 72);
        let folded_side = tree_row_line(&tree, 3, tree.visible_row(3).unwrap(), 72);

        assert!(line_text(&selected).starts_with("›"));
        assert!(line_text(&selected).contains("│  assistant: single child"));
        assert!(line_text(&folded_side).contains("└⊞ user: side branch"));
    }

    #[test]
    fn tool_row_uses_tool_name_label() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("run a command"),
                ),
                SessionEntry::new_message(
                    "tool".to_string(),
                    Some("user".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::tool_result("call-1", "shell", "ok", false),
                ),
            ],
            path: None,
        };
        let tree = tree_from(&transcript, &SessionLeafTarget::Entry("tool".to_string()));

        let text = line_text(&tree_row_line(
            &tree,
            tree.selected,
            tree.selected_row().unwrap(),
            48,
        ));

        assert!(text.contains("[shell]: ok"));
        assert!(!text.contains("[tool]"));
    }

    #[test]
    fn compaction_row_hides_checkpoint_summary_and_keeps_metadata() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![SessionEntry::new_compaction(
                "compact".to_string(),
                None,
                "2026-06-24T12:00:00.000Z".to_string(),
                SessionCompaction {
                    trigger: cersei_memory::SessionCompactionTrigger::Automatic,
                    source_revision: cersei_memory::SessionRevision::new(
                        0,
                        cersei_memory::SessionRevisionLeaf::Root,
                    ),
                    source_boundary: "run-boundary".to_string(),
                    messages: vec![cersei_types::Message::user(
                        "History processor:\nprivate model context",
                    )],
                },
            )],
            path: None,
        };
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("compact".to_string()),
        );

        let text = line_text(&tree_row_line(
            &tree,
            tree.selected,
            tree.selected_row().expect("compaction row should exist"),
            72,
        ));

        assert!(text.contains("[compact]:"));
        assert!(!text.contains("History processor:"));
        assert!(!text.contains("private model context"));
    }

    #[test]
    fn active_assistant_tool_call_uses_tool_name_label() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("search"),
                ),
                SessionEntry::new_message(
                    "assistant-tool".to_string(),
                    Some("user".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant_blocks(vec![ContentBlock::ToolCall {
                        id: "call-1".to_string(),
                        name: "search_code".to_string(),
                        arguments: serde_json::json!({"query": "dream"}),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: cersei_types::ProviderMetadata::default(),
                    }]),
                ),
                SessionEntry::new_message(
                    "tool-result".to_string(),
                    Some("assistant-tool".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::tool_result("call-1", "search_code", "done", false),
                ),
            ],
            path: None,
        };
        let tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant-tool".to_string()),
        );

        let text = line_text(&tree_row_line(
            &tree,
            tree.selected,
            tree.selected_row().unwrap(),
            64,
        ));

        assert!(text.contains("[search_code]:"));
        assert!(!text.contains("assistant:"));
        assert!(!text.contains("[tool]:"));
    }
}
