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
        accent_color, info_color, info_highlight_color, link_color, modal_bg, subtle_color,
        success_color, text_color, warning_color,
    },
};
use super::shell::{
    DialogLayout, dialog_layout, empty_list_line, render_dialog_header, render_modal_frame,
    render_selectable_list, selected_row_style,
};
const TREE_HEADER_LABEL: &str = "Session Tree";
pub(super) fn render_tree_overlay(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let layout = tree_dialog_layout(tree, area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(TREE_HEADER_LABEL, layout.header, buf);
    render_tree_list(tree, layout.list, buf);
    render_tree_panel(tree, layout.input, buf);
    render_footer(tree, layout.footer, buf);
}

fn tree_dialog_layout(tree: &TreeOverlay, area: Rect) -> DialogLayout {
    let width = area
        .width
        .saturating_sub(8)
        .clamp(44, tree.mode.dialog_max_width())
        .min(area.width);
    let available_rows = area.height.saturating_sub(7).max(1);
    let content_rows = u16::try_from(tree.dialog_content_rows()).unwrap_or(u16::MAX);
    let visible_rows = content_rows.clamp(3, 18).min(available_rows);
    let height = visible_rows.saturating_add(7).min(area.height);
    dialog_layout(area, width, height, visible_rows)
}

fn render_tree_list(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    if tree.mode.shows_actions() {
        render_tree_actions(tree, area, buf);
        return;
    }

    let lines = if tree.is_loading() {
        vec![empty_list_line("Loading session tree...", area.width)]
    } else if tree.visible_len() == 0 {
        let message = if tree.search.is_empty() {
            "No entries in this session"
        } else {
            "No rows match this search"
        };
        vec![empty_list_line(message, area.width)]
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

fn render_tree_actions(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let lines = TreeOverlay::actions()
        .iter()
        .enumerate()
        .map(|(index, action)| {
            let marker = if index == tree.action_selected {
                "›"
            } else {
                " "
            };
            let line = format!("{marker} {}  {}", action.label(), action.description());
            Line::from(Span::styled(
                pad_to_width(
                    truncate_to_width_with_ellipsis(&line, usize::from(area.width)),
                    area.width,
                ),
                if index == tree.action_selected {
                    selected_row_style().fg(accent_color())
                } else {
                    Style::default().fg(text_color()).bg(modal_bg())
                },
            ))
        })
        .collect::<Vec<_>>();
    render_selectable_list(
        lines,
        Some(tree.action_selected),
        "",
        area,
        Style::default().fg(text_color()).bg(modal_bg()),
        selected_row_style().fg(accent_color()),
        buf,
    );
}

fn selected_tree_row(tree: &TreeOverlay, visible_height: u16) -> Option<usize> {
    if tree.is_loading() || tree.visible_len() == 0 {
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

fn render_tree_panel(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    buf.set_style(area, Style::default().fg(text_color()).bg(modal_bg()));
    let text = tree.panel_text();
    Paragraph::new(Span::styled(
        truncate_to_width_with_ellipsis(&text, usize::from(area.width)),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(area, buf);
}

fn render_footer(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let help = if tree.is_loading() {
        "loading"
    } else {
        tree.mode.help()
    };
    Paragraph::new(Span::styled(
        help,
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .wrap(ratatui::widgets::Wrap { trim: false })
    .render(area, buf);
}

fn tree_row_line(
    tree: &TreeOverlay,
    visible_index: usize,
    row: &mimir_memory::SessionTreeRow,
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
            .fg(kind_color(row.content.kind()))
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

    if tree.selected == visible_index && used_width >= usize::from(row_width) {
        let prefix = "… ";
        let label = row_label(tree, row);
        let reserved = prefix.len().saturating_add(label.len()).saturating_add(1);
        let body_width = usize::from(row_width).saturating_sub(reserved);
        let body = right_biased_text(&row_display_text(row), body_width);
        return Line::from(vec![
            Span::styled(prefix, selected_marker_style(tree, visible_index)),
            Span::styled(
                label,
                Style::default()
                    .fg(kind_color(row.content.kind()))
                    .bg(modal_bg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" ", Style::default().bg(modal_bg())),
            Span::styled(body, Style::default().fg(text_color()).bg(modal_bg())),
        ]);
    }
    let snippet = truncate_to_width_with_ellipsis(&row_display_text(row), remaining);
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
fn right_biased_text(text: &str, max_width: usize) -> String {
    if usize::from(text.cell_width()) <= max_width {
        return text.to_string();
    }
    if max_width <= 3 {
        return ".".repeat(max_width);
    }
    let tail_width = max_width - 3;
    let mut tail = String::new();
    let mut width = 0usize;
    for character in text.chars().rev() {
        let character = character.to_string();
        let character_width = usize::from(character.as_str().cell_width());
        if width.saturating_add(character_width) > tail_width {
            break;
        }
        tail.insert_str(0, &character);
        width = width.saturating_add(character_width);
    }
    format!("...{tail}")
}

fn row_display_text(row: &mimir_memory::SessionTreeRow) -> String {
    let mimir_memory::SessionTreeRowContent::Tool { invocations, .. } = &row.content else {
        return row.content.display_text();
    };
    invocations
        .iter()
        .map(tool_invocation_display_text)
        .collect::<Vec<_>>()
        .join(" · ")
}

fn tool_invocation_display_text(invocation: &mimir_memory::SessionTreeToolInvocation) -> String {
    let Some(object) = invocation.arguments.as_object() else {
        return invocation.name.clone();
    };
    let preferred = ["command", "path", "file_path", "query", "pattern", "url"]
        .into_iter()
        .find_map(|key| object.get(key).and_then(serde_json::Value::as_str));
    if let Some(value) = preferred {
        return value.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let summary = object
        .iter()
        .take(2)
        .map(|(key, value)| {
            let value = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_string);
            format!("{key}={value}")
        })
        .collect::<Vec<_>>()
        .join(" · ");
    if summary.is_empty() {
        invocation.name.clone()
    } else {
        summary
    }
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
fn row_label(_tree: &TreeOverlay, row: &mimir_memory::SessionTreeRow) -> String {
    match &row.content {
        mimir_memory::SessionTreeRowContent::User { .. } => "user:".to_string(),
        mimir_memory::SessionTreeRowContent::Assistant { is_error, .. } => {
            if *is_error { "[error]:" } else { "assistant:" }.to_string()
        }
        mimir_memory::SessionTreeRowContent::Tool {
            invocations,
            pending,
        } => {
            let name = if invocations.len() == 1 {
                invocations[0].name.clone()
            } else {
                format!("{} tools", invocations.len())
            };
            if *pending {
                format!("[{name}…]:")
            } else {
                format!("[{name}]:")
            }
        }
        mimir_memory::SessionTreeRowContent::System { .. } => "[system]:".to_string(),
        mimir_memory::SessionTreeRowContent::Compaction { .. } => "[compact]:".to_string(),
        mimir_memory::SessionTreeRowContent::BranchSummary { .. } => {
            "[branch summary]:".to_string()
        }
    }
}

fn kind_color(kind: mimir_memory::SessionTreeRowKind) -> Color {
    match kind {
        mimir_memory::SessionTreeRowKind::User => success_color(),
        mimir_memory::SessionTreeRowKind::Assistant => info_highlight_color(),
        mimir_memory::SessionTreeRowKind::Tool => link_color(),
        mimir_memory::SessionTreeRowKind::System => warning_color(),
        mimir_memory::SessionTreeRowKind::Compaction => info_color(),
        mimir_memory::SessionTreeRowKind::BranchSummary => accent_color(),
    }
}

#[cfg(test)]
mod tests {
    use mimir_memory::{
        SessionCompaction, SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeSnapshot,
    };
    use mimir_types::{ContentBlock, Message};

    use super::*;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect::<String>()
    }

    fn tree_from(transcript: &SessionTranscript, target: &SessionLeafTarget) -> TreeOverlay {
        let snapshot = SessionTreeSnapshot::from_transcript("test-session", transcript, target)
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
    fn tree_dialog_is_content_sized_and_actions_are_narrower() {
        let transcript = SessionTranscript {
            header: None,
            entries: vec![
                SessionEntry::new_message(
                    "user".to_string(),
                    None,
                    "2026-06-24T12:00:00.000Z".to_string(),
                    Message::user("hello"),
                ),
                SessionEntry::new_message(
                    "assistant".to_string(),
                    Some("user".to_string()),
                    "2026-06-24T12:00:01.000Z".to_string(),
                    Message::assistant("hi"),
                ),
            ],
            path: None,
        };
        let mut tree = tree_from(
            &transcript,
            &SessionLeafTarget::Entry("assistant".to_string()),
        );
        let area = Rect::new(0, 0, 160, 50);

        let browse = tree_dialog_layout(&tree, area);
        assert_eq!(browse.modal.width, 92);
        assert_eq!(browse.modal.height, 10);
        assert_eq!(browse.list.height, 3);

        tree.open_actions();
        let actions = tree_dialog_layout(&tree, area);
        assert_eq!(actions.modal.width, 76);
        assert_eq!(actions.modal.height, 11);
        assert_eq!(actions.list.height, 4);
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
        assert!(!line_text(&selected).contains('●'));
        assert!(line_text(&folded_side).contains("└⊟ user: side branch"));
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

        assert!(text.contains("[shell]:"), "{text:?}");
        assert!(
            !text.contains(" ok"),
            "result output must stay out of the tree: {text:?}"
        );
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
                    trigger: mimir_memory::SessionCompactionTrigger::Automatic,
                    source_revision: mimir_memory::SessionRevision::new(
                        0,
                        mimir_memory::SessionRevisionLeaf::Root,
                    ),
                    source_boundary: "run-boundary".to_string(),
                    usage: mimir_types::Usage::default(),
                    messages: vec![mimir_types::Message::user(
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
                        raw_arguments: None,
                        id: "call-1".to_string(),
                        name: "search_contents_by_grep".to_string(),
                        arguments: serde_json::json!({"query": "dream"}),
                        invocation: Some(mimir_types::ToolInvocation {
                            id: "invocation-1".into(),
                            start: mimir_tools::ToolPresentation::new(
                                mimir_tools::ToolDisplayKind::FileContentSearch,
                                "Search file contents",
                            ),
                        }),
                        provider_data: serde_json::Value::Null,

                        provider_metadata: mimir_types::ProviderMetadata::default(),
                    }]),
                ),
                SessionEntry::new_message(
                    "tool-result".to_string(),
                    Some("assistant-tool".to_string()),
                    "2026-06-24T12:00:02.000Z".to_string(),
                    Message::tool_result("call-1", "search_contents_by_grep", "done", false),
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

        assert!(text.contains("[search_contents_by_grep…]:"), "{text:?}");
        assert!(text.contains("dream"), "{text:?}");
        assert!(!text.contains("assistant:"));
        assert!(!text.contains("[tool]:"));
    }
}
