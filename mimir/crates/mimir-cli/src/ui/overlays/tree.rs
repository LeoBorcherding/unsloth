use std::borrow::Cow;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{TreeActionChoice, TreeOverlay, TreeOverlayMode};

use super::super::{
    action_chooser::{ActionChoice, render_action_chooser},
    layout::pad_to_width,
    text::width::truncate_to_width_with_ellipsis,
    theme::{ACCENT, BLUE, CYAN, ERROR, GREEN, MAGENTA, MODAL_BG, SUBTLE_TEXT, TEXT, YELLOW},
};
use super::shell::{
    DialogLayout, SESSIONS_HEADER_RUNES, dialog_layout, empty_list_line, render_dialog_header,
    render_editor, render_modal_frame, render_selectable_list, selected_row_style,
};

const TREE_DIALOG_WIDTH: u16 = 92;
const TREE_DIALOG_HEIGHT: u16 = 28;
const TREE_VISIBLE_ROWS: u16 = 14;
const TREE_HEADER_LABEL: &str = "Session Tree";

pub(super) fn render_tree_overlay(
    tree: &TreeOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let layout = tree_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(TREE_HEADER_LABEL, SESSIONS_HEADER_RUNES, layout.header, buf);
    if tree.mode == TreeOverlayMode::Browse {
        render_tree_list(tree, layout.list, buf);
        render_tree_panel(tree, layout.input, cursor_visible, buf);
    } else {
        let panel_area = Rect::new(
            layout.input.x,
            layout.input.y,
            layout.input.width,
            layout.list.bottom().saturating_sub(layout.input.y),
        );
        render_tree_panel(tree, panel_area, cursor_visible, buf);
    }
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
            Style::default().fg(ERROR).bg(MODAL_BG),
        ))]
    } else if tree.visible_len() == 0 {
        vec![empty_list_line("No entries in this session", area.width)]
    } else {
        (0..tree.visible_len())
            .filter_map(|index| tree.visible_row(index))
            .map(|row| tree_row_line(tree, row, area.width))
            .collect::<Vec<_>>()
    };

    render_selectable_list(
        lines,
        (tree.error.is_none() && tree.visible_len() > 0).then_some(tree.selected),
        "",
        area,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style().fg(ACCENT),
        buf,
    );
}

fn render_tree_panel(tree: &TreeOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let panel = Rect::new(area.x, area.y, area.width, area.height.min(8));
    buf.set_style(panel, Style::default().fg(TEXT).bg(MODAL_BG));
    if tree.mode == TreeOverlayMode::Browse {
        Paragraph::new(Span::styled(
            "Enter opens actions · f forks the selected point",
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        ))
        .render(area, buf);
        return;
    }

    let choices = summary_choices(tree);
    render_action_chooser("Choose action", &choices, panel, buf);
    if tree.mode != TreeOverlayMode::EditCustomPrompt {
        return;
    }

    let editor_area = Rect::new(
        area.x.saturating_add(2),
        area.y.saturating_add(6),
        area.width,
        1,
    );
    render_editor(
        &tree.custom_prompt,
        editor_area,
        true,
        cursor_visible,
        Some("custom summary prompt"),
        buf,
    );
}

fn render_footer(tree: &TreeOverlay, area: Rect, buf: &mut Buffer) {
    let help = match tree.mode {
        TreeOverlayMode::Browse => {
            "up/down move · left/right fold · enter actions · f fork · esc close"
        }
        TreeOverlayMode::ChooseSummary => "up/down choose · enter accept · esc back",
        TreeOverlayMode::EditCustomPrompt => {
            "type prompt · left/right cursor · enter accept · esc back"
        }
    };
    Paragraph::new(Span::styled(
        help,
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(area, buf);
}

fn summary_choices(tree: &TreeOverlay) -> Vec<ActionChoice<'static>> {
    [
        (
            TreeActionChoice::ContinueHere,
            "Continue here",
            "continue from selected point",
        ),
        (
            TreeActionChoice::Summarize,
            "Summarize branch",
            "append branch context",
        ),
        (
            TreeActionChoice::SummarizeCustom,
            "Custom summary",
            "add local instructions",
        ),
        (
            TreeActionChoice::ForkSession,
            "Fork session",
            "copy this path into a new session",
        ),
    ]
    .into_iter()
    .map(|(choice, label, description)| ActionChoice {
        label,
        description: Cow::Borrowed(description),
        selected: tree.selected_action_choice() == choice,
    })
    .collect()
}

fn tree_row_line(
    tree: &TreeOverlay,
    row: &cersei::memory::SessionTreeRow,
    row_width: u16,
) -> Line<'static> {
    let mut spans = Vec::new();
    let mut used_width = 0usize;
    push_span(
        &mut spans,
        active_marker(row),
        marker_style(row),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        &mut used_width,
    );
    push_span(
        &mut spans,
        "  ".repeat(row.depth.min(12)),
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        &mut used_width,
    );
    push_span(
        &mut spans,
        fold_marker(tree, row),
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        &mut used_width,
    );
    push_span(
        &mut spans,
        " ",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        &mut used_width,
    );
    push_span(
        &mut spans,
        row.kind.badge(),
        Style::default()
            .fg(kind_color(row.kind))
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD),
        &mut used_width,
    );
    if row.child_count > 0 {
        push_span(
            &mut spans,
            format!(" +{}", row.child_count),
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
            &mut used_width,
        );
    }
    push_span(
        &mut spans,
        " ",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        &mut used_width,
    );

    let remaining = usize::from(row_width).saturating_sub(used_width);
    let snippet = truncate_to_width_with_ellipsis(&row.snippet, remaining);
    push_span(
        &mut spans,
        snippet,
        Style::default().fg(TEXT).bg(MODAL_BG),
        &mut used_width,
    );
    if used_width < usize::from(row_width) {
        push_span(
            &mut spans,
            " ".repeat(usize::from(row_width) - used_width),
            Style::default().fg(TEXT).bg(MODAL_BG),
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

fn active_marker(row: &cersei::memory::SessionTreeRow) -> &'static str {
    if row.is_active_leaf {
        "*"
    } else if row.on_active_path {
        "|"
    } else {
        " "
    }
}

fn marker_style(row: &cersei::memory::SessionTreeRow) -> Style {
    let color = if row.is_active_leaf {
        ACCENT
    } else if row.on_active_path {
        CYAN
    } else {
        SUBTLE_TEXT
    };
    Style::default().fg(color).bg(MODAL_BG)
}

fn fold_marker(tree: &TreeOverlay, row: &cersei::memory::SessionTreeRow) -> &'static str {
    if row.child_count == 0 {
        " "
    } else if tree.is_folded(&row.entry_id) {
        ">"
    } else {
        "v"
    }
}

const fn kind_color(kind: cersei::memory::SessionTreeRowKind) -> Color {
    match kind {
        cersei::memory::SessionTreeRowKind::User => GREEN,
        cersei::memory::SessionTreeRowKind::Assistant => BLUE,
        cersei::memory::SessionTreeRowKind::Tool => CYAN,
        cersei::memory::SessionTreeRowKind::System => MAGENTA,
        cersei::memory::SessionTreeRowKind::Compaction => YELLOW,
        cersei::memory::SessionTreeRowKind::BranchSummary => ACCENT,
    }
}

#[cfg(test)]
fn tree_row_text(row: &cersei::memory::SessionTreeRow, row_width: u16) -> String {
    let width = usize::from(row_width);
    let active = if row.is_active_leaf {
        "*"
    } else if row.on_active_path {
        "|"
    } else {
        " "
    };
    let indent = "  ".repeat(row.depth.min(12));
    let children = if row.child_count == 0 {
        String::new()
    } else {
        format!(" +{}", row.child_count)
    };
    let prefix = format!("{active} {indent}{}{} ", row.kind.badge(), children);
    let prefix_width = usize::from(prefix.as_str().cell_width());
    if prefix_width >= width {
        return pad_to_width(truncate_to_width_with_ellipsis(&prefix, width), row_width);
    }
    let snippet_width = width.saturating_sub(prefix_width);
    let snippet = truncate_to_width_with_ellipsis(&row.snippet, snippet_width);
    pad_to_width(format!("{prefix}{snippet}"), row_width)
}

#[cfg(test)]
mod tests {
    use cersei::memory::{
        SessionEntry, SessionLeafTarget, SessionTranscript, SessionTreeRow, SessionTreeRowKind,
    };
    use cersei::types::Message;
    use ratatui::{buffer::Buffer, layout::Rect};

    use crate::state::TreeOverlayMode;

    use super::super::shell::test_support::buffer_text;
    use super::*;

    #[test]
    fn tree_row_shows_badge_children_and_active_marker() {
        let row = SessionTreeRow {
            entry_id: "entry".to_string(),
            parent_id: None,
            depth: 1,
            kind: SessionTreeRowKind::User,
            on_active_path: true,
            is_active_leaf: true,
            child_count: 2,
            timestamp: "2026-06-02T08:23:49.000Z".to_string(),
            snippet: "hello branch".to_string(),
            prompt_text: Some("hello branch".to_string()),
        };

        let text = tree_row_text(&row, 48);

        assert!(text.contains('*'));
        assert!(text.contains("[user]"));
        assert!(text.contains("+2"));
        assert!(text.contains("hello branch"));
    }

    #[test]
    fn action_mode_hides_tree_rows_behind_chooser() {
        let area = Rect::new(0, 0, 120, 40);
        let mut buffer = Buffer::empty(area);
        let transcript = SessionTranscript {
            header: None,
            entries: vec![SessionEntry::new_message(
                "entry".to_string(),
                None,
                "2026-06-02T08:23:49.000Z".to_string(),
                Message::user("row text should not render under chooser"),
            )],
            path: None,
        };
        let mut tree = TreeOverlay::new(&transcript, &SessionLeafTarget::Entry("entry".into()));
        tree.mode = TreeOverlayMode::ChooseSummary;

        render_tree_overlay(&tree, area, true, &mut buffer);
        let text = buffer_text(&buffer);

        assert!(text.contains("Choose action"));
        assert!(text.contains("Continue here"));
        assert!(!text.contains("row text should not render under chooser"));
    }
}
