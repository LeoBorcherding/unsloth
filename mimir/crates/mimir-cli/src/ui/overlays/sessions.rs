use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};
use unicode_width::UnicodeWidthStr;

use crate::{
    session::{SessionListItem, relative_time},
    state::SessionsOverlay,
};

use super::super::{
    layout::pad_to_width,
    theme::{APP_BG, ERROR, HIGHLIGHT_BG, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    DialogLayout, dialog_layout, modal_block, render_dialog_header, render_inline_editor,
};

const SESSIONS_DIALOG_WIDTH: u16 = 64;
const SESSIONS_DIALOG_HEIGHT: u16 = 18;
const SESSIONS_VISIBLE_ROWS: u16 = 9;
const SESSIONS_HEADER_LABEL: &str = "Sessions";

pub(super) fn render_sessions_overlay(
    sessions: &SessionsOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let layout = sessions_dialog_layout(area);
    Clear.render(layout.modal, buf);
    let block = modal_block();
    block.render(layout.modal, buf);

    render_dialog_header(SESSIONS_HEADER_LABEL, layout.header, buf);
    render_inline_editor(&sessions.filter, layout.input, cursor_visible, buf);

    let filtered_sessions = sessions.filtered_sessions();
    let session_lines = session_lines(
        &filtered_sessions,
        sessions.selected,
        layout.list.width,
        sessions.error.as_deref(),
    );
    Paragraph::new(session_lines)
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
        .render(layout.list, buf);

    Paragraph::new(Span::styled(
        "↑/↓ choose · type filter · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(layout.footer, buf);
}

fn sessions_dialog_layout(area: Rect) -> DialogLayout {
    dialog_layout(
        area,
        SESSIONS_DIALOG_WIDTH,
        SESSIONS_DIALOG_HEIGHT,
        SESSIONS_VISIBLE_ROWS,
    )
}

fn session_lines(
    sessions: &[&SessionListItem],
    selected: usize,
    row_width: u16,
    error: Option<&str>,
) -> Vec<Line<'static>> {
    if let Some(error) = error {
        return vec![Line::from(Span::styled(
            pad_to_width(error.to_string(), row_width),
            Style::default().fg(ERROR).bg(MODAL_BG),
        ))];
    }

    if sessions.is_empty() {
        return vec![Line::from(Span::styled(
            pad_to_width("No sessions found".to_string(), row_width),
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        ))];
    }

    let visible_rows = usize::from(SESSIONS_VISIBLE_ROWS);
    let start = selected.saturating_sub(visible_rows.saturating_sub(1));
    let now = chrono::Utc::now();
    sessions
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows)
        .map(|(index, session)| {
            let style = if index == selected {
                Style::default()
                    .fg(APP_BG)
                    .bg(HIGHLIGHT_BG)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(TEXT).bg(MODAL_BG)
            };
            Line::from(Span::styled(
                session_row_text(session, now, row_width),
                style,
            ))
        })
        .collect()
}

fn session_row_text(
    session: &SessionListItem,
    now: chrono::DateTime<chrono::Utc>,
    row_width: u16,
) -> String {
    let width = usize::from(row_width);
    let time = relative_time(now, session.updated_at);
    let time_width = UnicodeWidthStr::width(time.as_str());
    if time_width.saturating_add(2) >= width {
        return pad_to_width(time, row_width);
    }

    let title_width = width.saturating_sub(time_width).saturating_sub(2);
    let title = truncate_to_width(&session.title, title_width);
    let visible_title_width = UnicodeWidthStr::width(title.as_str());
    let gap = width.saturating_sub(visible_title_width + time_width);
    format!("{title}{}{time}", " ".repeat(gap))
}

fn truncate_to_width(text: &str, max_width: usize) -> String {
    const ELLIPSIS: &str = "...";
    let text_width = UnicodeWidthStr::width(text);
    if text_width <= max_width {
        return text.to_string();
    }
    if max_width <= ELLIPSIS.len() {
        return ".".repeat(max_width);
    }

    let content_width = max_width - ELLIPSIS.len();
    let mut output = String::new();
    let mut width = 0;
    for character in text.chars() {
        let character_width = UnicodeWidthStr::width(character.to_string().as_str());
        if width + character_width > content_width {
            break;
        }
        output.push(character);
        width += character_width;
    }
    output.push_str(ELLIPSIS);
    output
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};
    use unicode_width::UnicodeWidthStr;

    use super::super::shell::{HEADER_ORNAMENT, test_support::buffer_row};
    use super::*;

    #[test]
    fn session_row_aligns_time_to_right_edge() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-06-08T12:00:00Z")
            .expect("valid timestamp")
            .with_timezone(&chrono::Utc);
        let session = SessionListItem {
            id: "session-a".to_string(),
            path: std::path::PathBuf::from("session-a.jsonl"),
            title: "Build the sessions list view".to_string(),
            updated_at: now - chrono::Duration::minutes(12),
        };

        let row = session_row_text(&session, now, 48);

        assert!(row.starts_with("Build the sessions list view"));
        assert!(row.ends_with("12 minutes ago"));
        assert_eq!(UnicodeWidthStr::width(row.as_str()), 48);
    }

    #[test]
    fn long_session_title_truncates_with_dots() {
        let title = truncate_to_width("make the session row title fit cleanly", 16);

        assert_eq!(title, "make the sess...");
        assert_eq!(UnicodeWidthStr::width(title.as_str()), 16);
    }

    #[test]
    fn sessions_header_and_search_render_inside_modal() {
        let sessions = SessionsOverlay::new(Vec::new());
        let area = Rect::new(0, 0, 90, 28);
        let mut buffer = Buffer::empty(area);

        render_sessions_overlay(&sessions, area, true, &mut buffer);

        let layout = sessions_dialog_layout(area);
        let header_row = buffer_row(&buffer, area, layout.header.y);
        let input_row = buffer_row(&buffer, area, layout.input.y);
        assert!(header_row.contains(SESSIONS_HEADER_LABEL));
        assert!(header_row.contains(HEADER_ORNAMENT));
        assert!(input_row.contains(">"));
    }

    #[test]
    fn sessions_dialog_is_narrower_than_before() {
        let area = Rect::new(0, 0, 90, 28);
        let layout = sessions_dialog_layout(area);

        assert_eq!(layout.modal.width, SESSIONS_DIALOG_WIDTH);
        assert_eq!(SESSIONS_DIALOG_WIDTH, 64);
    }
}
