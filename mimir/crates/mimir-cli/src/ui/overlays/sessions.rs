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
    text::width::truncate_to_width_with_ellipsis,
    theme::{error_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    DialogLayout, dialog_layout, empty_list_line, justify_between, key_hints, render_dialog_header,
    render_inline_editor, render_modal_frame, render_selectable_list,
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

    render_dialog_header(SESSIONS_HEADER_LABEL, layout.header, buf);
    render_inline_editor(&sessions.filter, layout.input, cursor_visible, buf);

    let filtered_sessions = sessions.filtered_sessions();
    let session_lines = session_lines(
        &filtered_sessions,
        layout.list.width,
        sessions.loading,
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
        Style::default().fg(text_color()).bg(modal_bg()),
        buf,
    );

    Paragraph::new(key_hints(
        "↑/↓ choose · enter resume · esc back",
        Style::default().bg(modal_bg()),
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
    loading: bool,
    error: Option<&str>,
) -> Vec<Line<'static>> {
    if loading {
        return vec![Line::from(Span::styled(
            pad_to_width("Loading sessions...".to_string(), row_width),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))];
    }

    if let Some(error) = error {
        return vec![Line::from(Span::styled(
            pad_to_width(error.to_string(), row_width),
            Style::default().fg(error_color()).bg(modal_bg()),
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
                Style::default().fg(text_color()).bg(modal_bg()),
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
    let relative = relative_time(now, session.updated_at);
    let time = if width >= 64 {
        let unit = if session.message_count == 1 {
            "msg"
        } else {
            "msgs"
        };
        format!("{} {unit} · {relative}", session.message_count)
    } else {
        relative
    };
    let time_width = usize::from(time.as_str().cell_width());
    if time_width.saturating_add(2) >= width {
        return pad_to_width(time, row_width);
    }

    let title_width = width.saturating_sub(time_width).saturating_sub(2);
    let title = truncate_to_width_with_ellipsis(&session.title, title_width);
    justify_between(&title, &time, row_width)
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, buffer::CellWidth, layout::Rect};

    use mimir_types::Message;

    use super::super::shell::test_support::buffer_row;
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

    #[tokio::test]
    async fn session_row_uses_real_task_instead_of_compaction_checkpoint() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(
            tempdir.path().join("session-a.jsonl"),
            [
                serde_json::json!({
                    "type": "session",
                    "version": 10,
                    "id": "session-a",
                    "timestamp": "2026-06-08T10:00:00Z",
                    "cwd": std::env::current_dir()
                        .expect("current directory should be available"),
                }),
                serde_json::json!({
                    "type": "message",
                    "id": "task",
                    "parentId": null,
                    "timestamp": "2026-06-08T10:00:01Z",
                    "payload": Message::user("fix the session list title"),
                }),
                serde_json::json!({
                    "type": "message",
                    "id": "answer",
                    "parentId": "task",
                    "timestamp": "2026-06-08T10:00:02Z",
                    "payload": Message::assistant("working"),
                }),
                serde_json::json!({
                    "type": "compaction",
                    "id": "compact",
                    "parentId": "answer",
                    "timestamp": "2026-06-08T10:00:03Z",
                    "payload": {
                        "trigger": "automatic",
                        "sourceRevision": {
                            "generation": 2,
                            "activeLeaf": {"type": "entry", "entryId": "answer"}
                        },
                        "sourceBoundary": "answer",
                        "usage": mimir_types::Usage::default(),
                        "messages": [Message::user("History processor: private checkpoint")]
                    }
                }),
            ]
            .map(|value| value.to_string())
            .join("\n"),
        )
        .expect("session fixture should be written");
        let listing = mimir_memory::JsonlSessionStore::new(tempdir.path())
            .sessions(tokio_util::sync::CancellationToken::new())
            .await
            .expect("sessions should load");
        let session = listing.sessions.first().expect("session should be listed");
        let now = chrono::DateTime::parse_from_rfc3339("2026-06-08T12:00:00Z")
            .expect("valid timestamp")
            .with_timezone(&chrono::Utc);

        let row = session_row_text(session, now, 64);

        assert!(row.contains("fix the session list title"));
        assert!(!row.contains("History processor:"));
        assert!(!row.contains("private checkpoint"));
    }

    #[test]
    fn long_session_title_truncates_with_dots() {
        let title = truncate_to_width_with_ellipsis("make the session row title fit cleanly", 16);

        assert_eq!(title, "make the sess...");
        assert_eq!(title.as_str().cell_width(), 16);
    }

    #[test]
    fn sessions_modal_row_geometry_style_matrix() {
        let sessions = SessionsOverlay::new(Vec::new());
        let area = Rect::new(0, 0, 90, 28);
        let mut buffer = Buffer::empty(area);
        render_sessions_overlay(&sessions, area, true, &mut buffer);
        let layout = sessions_dialog_layout(area);
        let cases = [
            ("header label", layout.header.y, SESSIONS_HEADER_LABEL, true),
            ("header diagonal", layout.header.y, "╱", true),
            ("search prompt", layout.input.y, ">", true),
            (
                "modal top excludes header",
                layout.modal.y,
                SESSIONS_HEADER_LABEL,
                false,
            ),
        ];
        for (case, row, needle, expected) in cases {
            let text = buffer_row(&buffer, area, row);
            assert_eq!(
                text.contains(needle),
                expected,
                "{case}: row {row}: {text:?}"
            );
        }
        assert!(layout.header.y < layout.input.y, "header precedes search");
        assert!(layout.input.y < layout.list.y, "search precedes list");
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
