use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    session::{SessionListItem, relative_time},
    state::SessionsOverlay,
};

use super::super::{
    layout::pad_to_width,
    theme::{ERROR, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    DialogLayout, SESSIONS_HEADER_RUNES, dialog_layout, empty_list_line, justify_between,
    render_dialog_header, render_inline_editor, render_modal_frame, render_selectable_list,
    selected_row_style,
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
    render_modal_frame(layout.modal, buf);

    render_dialog_header(
        SESSIONS_HEADER_LABEL,
        SESSIONS_HEADER_RUNES,
        layout.header,
        buf,
    );
    render_inline_editor(&sessions.filter, layout.input, cursor_visible, buf);

    let filtered_sessions = sessions.filtered_sessions();
    let session_lines = session_lines(
        &filtered_sessions,
        layout.list.width,
        sessions.error.as_deref(),
    );
    render_selectable_list(
        session_lines,
        selected_session_index(
            filtered_sessions.len(),
            sessions.error.is_none(),
            sessions.selected,
        ),
        "",
        layout.list,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    Paragraph::new(Span::styled(
        "↑/↓ choose · enter resume · esc back",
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
        return vec![empty_list_line("No sessions found", row_width)];
    }

    let now = chrono::Utc::now();
    sessions
        .iter()
        .map(|session| {
            Line::from(Span::styled(
                session_row_text(session, now, row_width),
                Style::default().fg(TEXT).bg(MODAL_BG),
            ))
        })
        .collect()
}

const fn selected_session_index(
    session_count: usize,
    can_select: bool,
    selected: usize,
) -> Option<usize> {
    if can_select && session_count > 0 {
        Some(selected)
    } else {
        None
    }
}

fn session_row_text(
    session: &SessionListItem,
    now: chrono::DateTime<chrono::Utc>,
    row_width: u16,
) -> String {
    let width = usize::from(row_width);
    let time = relative_time(now, session.updated_at);
    let time_width = usize::from(time.as_str().cell_width());
    if time_width.saturating_add(2) >= width {
        return pad_to_width(time, row_width);
    }

    let title_width = width.saturating_sub(time_width).saturating_sub(2);
    let title = truncate_to_width(&session.title, title_width);
    justify_between(&title, &time, row_width)
}

fn truncate_to_width(text: &str, max_width: usize) -> String {
    const ELLIPSIS: &str = "...";
    let text_width = usize::from(text.cell_width());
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
        let character_width = usize::from(character.to_string().cell_width());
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
    use ratatui::{buffer::Buffer, buffer::CellWidth, layout::Rect};

    use super::super::shell::{SESSIONS_HEADER_RUNES, test_support::buffer_row};
    use super::*;

    #[test]
    fn session_row_aligns_time_to_right_edge() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-06-08T12:00:00Z")
            .expect("valid timestamp")
            .with_timezone(&chrono::Utc);
        let session = SessionListItem {
            id: "session-a".to_string(),
            path: Some(std::path::PathBuf::from("session-a.jsonl")),
            cwd: Some(std::path::PathBuf::from("/workspace/app")),
            created_at: now - chrono::Duration::minutes(15),
            updated_at: now - chrono::Duration::minutes(12),
            title: "Build the sessions list view".to_string(),
            message_count: 2,
            model: None,
        };

        let row = session_row_text(&session, now, 48);

        assert!(row.starts_with("Build the sessions list view"));
        assert!(row.ends_with("12 minutes ago"));
        assert_eq!(row.as_str().cell_width(), 48);
    }

    #[test]
    fn long_session_title_truncates_with_dots() {
        let title = truncate_to_width("make the session row title fit cleanly", 16);

        assert_eq!(title, "make the sess...");
        assert_eq!(title.as_str().cell_width(), 16);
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
        assert!(header_row.contains(SESSIONS_HEADER_RUNES[0]));
        assert!(input_row.contains('>'));
    }

    #[test]
    fn sessions_dialog_keeps_search_and_footer_visible() {
        let area = Rect::new(0, 0, 90, 28);
        let layout = sessions_dialog_layout(area);

        assert!(layout.modal.width < area.width);
        assert!(layout.input.y < layout.list.y);
        assert!(layout.list.bottom() <= layout.footer.y);
    }
}
