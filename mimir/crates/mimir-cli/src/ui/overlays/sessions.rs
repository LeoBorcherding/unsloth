use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::{
    session::{SessionListItem, relative_time},
    state::SessionsOverlay,
};

use super::super::{
    path::format_path,
    text::width::truncate_to_width_with_ellipsis,
    theme::{error_color, info_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    FamilyFrame, RowFocus, family_layout, render_editor, render_family_frame, render_message,
    render_rows, row_line,
};

const SESSIONS_DIALOG_WIDTH: u16 = 88;
const SESSIONS_MIN_BODY_ROWS: u16 = 6;
const SESSIONS_MAX_BODY_ROWS: u16 = 12;

fn sessions_frame(sessions: &SessionsOverlay) -> FamilyFrame {
    FamilyFrame {
        title: if sessions.all_folders {
            "Sessions · all folders".to_string()
        } else {
            "Sessions".to_string()
        },
        badge: if sessions.loading {
            "Loading".to_string()
        } else if sessions.searching {
            "Searching".to_string()
        } else if sessions.search_query().is_empty() {
            format!("{} saved", sessions.sessions.len())
        } else {
            format!(
                "{} of {}",
                sessions.filtered_sessions().len(),
                sessions.sessions.len()
            )
        },
        width: SESSIONS_DIALOG_WIDTH,
        body_rows: u16::try_from(sessions.sessions.len())
            .unwrap_or(u16::MAX)
            .clamp(SESSIONS_MIN_BODY_ROWS, SESSIONS_MAX_BODY_ROWS),
        band_rows: 2,
        hints: if sessions.details.is_some() {
            vec![("↑↓", "scroll"), ("Esc", "back")]
        } else {
            vec![
                ("↵", "resume"),
                (
                    "Ctrl+A",
                    if sessions.all_folders {
                        "this folder"
                    } else {
                        "all folders"
                    },
                ),
                ("F5", "reload"),
                ("F3", "detail"),
                ("Ctrl+L", "clear"),
                ("Esc", "back"),
            ]
        },
    }
}

/// Rows the open list, or its details view, shows in `area`, for paging.
pub(super) fn page_rows(sessions: &SessionsOverlay, area: Rect) -> usize {
    family_layout(&sessions_frame(sessions), area)
        .map_or(0, |layout| usize::from(layout.body.height))
}

/// One-line title and time rows with the highlighted session's metadata in the band below.
pub(super) fn render_sessions_overlay(
    sessions: &SessionsOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let Some(layout) = render_family_frame(&sessions_frame(sessions), area, buf) else {
        return;
    };
    render_editor(
        &sessions.filter,
        layout.search,
        sessions.details.is_none(),
        cursor_visible,
        Some("Search titles and conversations"),
        buf,
    );

    let selected = sessions.selected_session();
    if let (Some(scroll), Some(session)) = (sessions.details, &selected) {
        render_details(
            session,
            sessions.is_current(session),
            scroll,
            layout.body,
            buf,
        );
    } else {
        render_body(sessions, layout.body, buf);
    }
    render_band(sessions, selected.as_ref(), layout.band, buf);
}

fn render_body(sessions: &SessionsOverlay, area: Rect, buf: &mut Buffer) {
    if sessions.loading {
        render_message("Loading sessions...", subtle_color(), area, buf);
        return;
    }
    if let Some(error) = &sessions.error {
        render_message(&format!("{error} F5 retries."), error_color(), area, buf);
        return;
    }
    if sessions.sessions.is_empty() {
        render_message("No saved sessions.", subtle_color(), area, buf);
        return;
    }
    let filtered = sessions.filtered_sessions();
    if filtered.is_empty() {
        let message = if sessions.searching {
            "Searching conversations..."
        } else {
            "No matches. Ctrl+L clears search."
        };
        render_message(message, subtle_color(), area, buf);
        return;
    }
    let now = chrono::Utc::now();
    let row_width = area.width.saturating_sub(2);
    let lines = filtered
        .iter()
        .map(|session| {
            session_line(
                session,
                sessions.is_current(session),
                sessions.all_folders,
                now,
                row_width,
            )
        })
        .collect();
    render_rows(
        lines,
        Some(sessions.selected),
        sessions.list_start(usize::from(area.height)),
        RowFocus::Focused,
        area,
        buf,
    );
}

fn session_line(
    session: &SessionListItem,
    current: bool,
    show_folder: bool,
    now: chrono::DateTime<chrono::Utc>,
    width: u16,
) -> Line<'static> {
    let mut right = Vec::new();
    if current {
        right.push(Span::styled(
            "current · ",
            Style::default().fg(info_color()).bg(modal_bg()),
        ));
    }
    // The band below names the full folder; the row only tells projects apart.
    if show_folder && let Some(folder) = session.cwd.as_deref().and_then(std::path::Path::file_name)
    {
        right.push(Span::styled(
            format!("{} · ", folder.to_string_lossy()),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ));
    }
    right.push(Span::styled(
        relative_time(now, session.updated_at),
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ));
    row_line(
        vec![Span::styled(
            session.title.clone(),
            Style::default().fg(text_color()).bg(modal_bg()),
        )],
        right,
        width,
    )
}

/// Metadata of the highlighted session from its listing projection; history is never read here.
fn render_band(
    sessions: &SessionsOverlay,
    selected: Option<&SessionListItem>,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    let mut lines = Vec::new();
    if let Some(notice) = &sessions.notice {
        lines.push(Line::from(Span::styled(
            notice.clone(),
            Style::default().fg(info_color()).bg(modal_bg()),
        )));
    } else if let Some(session) = selected {
        lines.push(Line::from(Span::styled(
            session_summary(session, usize::from(area.width)),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        )));
    }
    if let Some(session) = selected
        && lines.len() < usize::from(area.height)
    {
        // A conversation match shows why it matched; F3 still names the session ID.
        let identity = sessions.excerpt(&session.id).map_or_else(
            || {
                vec![Span::styled(
                    format!("Session ID {}", session.id),
                    Style::default().fg(text_color()).bg(modal_bg()),
                )]
            },
            |excerpt| excerpt_spans(excerpt, &sessions.search_query()),
        );
        lines.push(row_line(
            identity,
            if sessions.details.is_none() {
                vec![Span::styled(
                    "F3 full detail",
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                )]
            } else {
                Vec::new()
            },
            area.width,
        ));
    }
    Paragraph::new(lines).render(area, buf);
}

/// The excerpt with every occurrence of a query term emphasized.
fn excerpt_spans(excerpt: &str, query: &str) -> Vec<Span<'static>> {
    let plain = Style::default().fg(info_color()).bg(modal_bg());
    if excerpt.is_empty() {
        return Vec::new();
    }
    let emphasis = plain.add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
    // Folding keeps byte offsets, so ranges found in the folded copy slice the excerpt.
    let folded = mimir_memory::fold(excerpt);
    let mut marked = vec![false; excerpt.len()];
    for term in mimir_memory::search_terms(query) {
        for (start, _) in folded.match_indices(term.as_str()) {
            marked[start..start + term.len()].fill(true);
        }
    }
    let mut spans = Vec::new();
    let mut start = 0;
    for index in excerpt
        .char_indices()
        .map(|(index, _)| index)
        .skip(1)
        .chain([excerpt.len()])
    {
        if index == excerpt.len() || marked[index] != marked[start] {
            let style = if marked[start] { emphasis } else { plain };
            spans.push(Span::styled(excerpt[start..index].to_string(), style));
            start = index;
        }
    }
    spans
}

/// `cwd · model · N messages`, omitting fields the listing does not know.
fn session_summary(session: &SessionListItem, width: usize) -> String {
    let messages = format!(
        "{} message{}",
        session.message_count,
        if session.message_count == 1 { "" } else { "s" }
    );
    let model = session.model.clone();
    let fixed = model
        .as_ref()
        .map_or(0, |model| model.as_str().cell_width() + 3)
        + messages.as_str().cell_width()
        + 3;
    let parts = session
        .cwd
        .as_ref()
        .map(|cwd| format_path(cwd, width.saturating_sub(usize::from(fixed)).max(8)))
        .into_iter()
        .chain(model)
        .chain(std::iter::once(messages))
        .collect::<Vec<_>>();
    truncate_to_width_with_ellipsis(&parts.join(" · "), width)
}

fn render_details(
    session: &SessionListItem,
    current: bool,
    scroll: u16,
    area: Rect,
    buf: &mut Buffer,
) {
    let mut fields = vec![
        (
            "Title",
            truncate_to_width_with_ellipsis(
                &session
                    .title
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                usize::from(area.width.saturating_sub(12)),
            ),
        ),
        ("Session ID", session.id.clone()),
    ];
    if let Some(cwd) = &session.cwd {
        fields.push(("Directory", cwd.display().to_string()));
    }
    if let Some(model) = &session.model {
        fields.push(("Model", model.clone()));
    }
    fields.push(("Messages", session.message_count.to_string()));
    if let Some(tokens) = session.last_request_tokens {
        fields.push((
            "Context",
            format!(
                "{} tokens at last request",
                crate::ui::status::compact_tokens(tokens)
            ),
        ));
    }
    fields.push(("Created", session.created_at.to_rfc3339()));
    fields.push(("Updated", session.updated_at.to_rfc3339()));
    if let Some(path) = &session.path {
        fields.push(("File", path.display().to_string()));
    }
    if current {
        fields.push(("State", "Open in this window".to_string()));
    }
    let lines = fields
        .into_iter()
        .map(|(label, value)| {
            Line::from(vec![
                Span::styled(
                    format!("{label:<12}"),
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                ),
                Span::styled(value, Style::default().fg(text_color()).bg(modal_bg())),
            ])
        })
        .collect::<Vec<_>>();
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .render(area, buf);
}

#[cfg(test)]
fn session_row_text(
    session: &SessionListItem,
    now: chrono::DateTime<chrono::Utc>,
    row_width: u16,
) -> String {
    let relative = relative_time(now, session.updated_at);
    let width = usize::from(row_width);
    let time_width = usize::from(relative.as_str().cell_width());
    if time_width.saturating_add(2) >= width {
        return super::super::layout::pad_to_width(relative, row_width);
    }
    let title = truncate_to_width_with_ellipsis(&session.title, width - time_width - 2);
    super::shell::justify_between(&title, &relative, row_width)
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
            last_request_tokens: None,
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
                    "version": 11,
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
    fn recorded_context_is_only_in_details_and_never_a_live_percentage() {
        let mut session = listed("saved", "Context details", 1);
        session.last_request_tokens = Some(42_000);
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(1, vec![session.clone()]);
        let (buffer, area) = render(&sessions, 100, 30);
        assert!(!rows(&buffer, area).join("\n").contains("42k"));
        let area = Rect::new(0, 0, 84, 20);
        let mut buffer = Buffer::empty(area);
        render_details(&session, false, 0, area, &mut buffer);
        let text = rows(&buffer, area).join("\n");
        assert!(
            text.contains("Context     42k tokens at last request"),
            "{text}"
        );
        assert!(!text.contains('%'), "{text}");
    }

    #[test]
    fn details_title_stays_on_one_line() {
        let session = listed("full-id", &"A long title with café and 界 ".repeat(8), 1);
        for width in [84, 54, 34] {
            let area = Rect::new(0, 0, width, 20);
            let mut buffer = Buffer::empty(area);
            render_details(&session, false, 0, area, &mut buffer);
            let text = rows(&buffer, area);
            assert!(text[0].starts_with("Title"));
            assert!(text[0].contains("..."), "{}", text.join("\n"));
            assert!(text[1].starts_with("Session ID"), "{}", text.join("\n"));
        }
    }

    fn listed(id: &str, title: &str, minutes: i64) -> SessionListItem {
        let now = chrono::Utc::now();
        SessionListItem {
            id: id.to_string(),
            path: None,
            cwd: Some(std::path::PathBuf::from("/workspace/mimir")),
            created_at: now - chrono::Duration::minutes(minutes + 5),
            last_request_tokens: None,
            updated_at: now - chrono::Duration::minutes(minutes),
            title: title.to_string(),
            message_count: 34,
            model: Some("chatgpt/gpt-6.1-sol".to_string()),
        }
    }

    fn render(sessions: &SessionsOverlay, width: u16, height: u16) -> (Buffer, Rect) {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_sessions_overlay(sessions, area, true, &mut buffer);
        (buffer, area)
    }

    fn rows(buffer: &Buffer, area: Rect) -> Vec<String> {
        (area.top()..area.bottom())
            .map(|y| buffer_row(buffer, area, y))
            .collect()
    }

    #[test]
    fn all_folders_names_each_row_folder() {
        let mut sessions = SessionsOverlay::loading(1, "open");
        let mut elsewhere = listed("other", "Fix provider discovery", 60);
        elsewhere.cwd = Some(std::path::PathBuf::from("/workspace/unsloth"));
        sessions.finish_loading(1, vec![listed("open", "Polish dialog", 8), elsewhere]);

        let (buffer, area) = render(&sessions, 100, 24);
        let text = rows(&buffer, area).join("\n");
        assert!(!text.contains("unsloth ·"), "{text}");
        assert!(text.contains("Ctrl+A all folders"), "{text}");

        sessions.all_folders = true;
        let (buffer, area) = render(&sessions, 100, 24);
        let text = rows(&buffer, area).join("\n");
        assert!(text.contains("Sessions · all folders"), "{text}");
        assert!(text.contains("unsloth · 1 hour ago"), "{text}");
        assert!(text.contains("current · mimir · 8 minutes ago"), "{text}");
        assert!(text.contains("Ctrl+A this folder"), "{text}");
    }

    #[test]
    fn conversation_matches_show_their_excerpt_and_search_progress() {
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(1, vec![listed("found", "Untitled", 8)]);
        sessions.filter.insert_str("tokenize");
        sessions.searching = true;
        let (buffer, area) = render(&sessions, 100, 24);
        let text = rows(&buffer, area).join("\n");
        assert!(text.contains("Searching"), "{text}");

        sessions.finish_content_search(
            "tokenize",
            std::collections::HashMap::from([(
                "found".to_string(),
                "…the bug is in tokenize()…".to_string(),
            )]),
        );
        let (buffer, area) = render(&sessions, 100, 24);
        let text = rows(&buffer, area).join("\n");
        assert!(text.contains("1 of 1"), "{text}");
        assert!(text.contains("…the bug is in tokenize()…"), "{text}");
        assert!(!text.contains("Session ID found"), "{text}");

        sessions.filter.insert_str(" elsewhere");
        sessions.clamp_selection();
        sessions.begin_content_search();
        sessions.finish_content_search(&sessions.search_query(), std::collections::HashMap::new());
        sessions.begin_content_search();
        let (buffer, area) = render(&sessions, 100, 24);
        let text = rows(&buffer, area).join("\n");
        assert!(text.contains("Searching conversations..."), "{text}");
    }

    #[test]
    fn excerpt_emphasizes_each_query_term() {
        let spans = excerpt_spans("…Tokenize() calls TOKENIZE…", "tokenize calls");
        let emphasized = spans
            .iter()
            .filter(|span| span.style.add_modifier.contains(Modifier::BOLD))
            .map(|span| span.content.as_ref())
            .collect::<Vec<_>>();
        assert_eq!(emphasized, ["Tokenize", "calls", "TOKENIZE"]);
        assert_eq!(
            spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>(),
            "…Tokenize() calls TOKENIZE…"
        );
    }

    #[test]
    fn one_line_rows_and_selected_metadata_band() {
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(
            1,
            vec![
                listed("open", "Polish the extensions dialog", 8),
                listed("other", "Fix provider discovery", 60),
            ],
        );
        sessions.select_next();

        for (width, height) in [(120, 32), (100, 30), (80, 24), (60, 18), (40, 12)] {
            let (buffer, area) = render(&sessions, width, height);
            let rows = rows(&buffer, area);
            let text = rows.join("\n");
            assert!(text.contains("Sessions"), "{width}x{height}\n{text}");
            assert!(
                text.contains("Session ID other"),
                "{width}x{height}\n{text}"
            );
            let selected = rows
                .iter()
                .find(|row| row.contains("→ Fix provider"))
                .unwrap_or_else(|| panic!("{width}x{height}\n{text}"));
            assert!(selected.contains("ago"), "{selected}");
            assert!(text.contains("Esc back"), "{width}x{height}\n{text}");
        }
        let (buffer, area) = render(&sessions, 100, 30);
        let text = rows(&buffer, area).join("\n");
        assert!(text.contains("current · 8 minutes ago"), "{text}");
        assert!(text.contains("chatgpt/gpt-6.1-sol · 34 messages"), "{text}");
        assert!(text.contains("/workspace/mimir"), "{text}");
    }

    #[test]
    fn loading_empty_and_failure_states_are_distinct() {
        let loading = SessionsOverlay::loading(1, "open");
        let (buffer, area) = render(&loading, 80, 24);
        assert!(rows(&buffer, area).join("").contains("Loading sessions..."));

        let mut empty = SessionsOverlay::loading(1, "open");
        empty.finish_loading(1, Vec::new());
        let (buffer, area) = render(&empty, 80, 24);
        assert!(rows(&buffer, area).join("").contains("No saved sessions."));

        let mut unmatched = SessionsOverlay::loading(1, "open");
        unmatched.finish_loading(1, vec![listed("a", "Alpha", 1)]);
        unmatched.filter.insert_str("zzz");
        unmatched.clamp_selection();
        let (buffer, area) = render(&unmatched, 80, 24);
        assert!(
            rows(&buffer, area)
                .join("")
                .contains("No matches. Ctrl+L clears search.")
        );

        let mut failed = SessionsOverlay::loading(1, "open");
        failed.fail_loading(1, "disk unavailable.");
        let (buffer, area) = render(&failed, 80, 24);
        assert!(
            rows(&buffer, area)
                .join("")
                .contains("disk unavailable. F5 retries.")
        );
    }

    #[test]
    fn details_show_complete_identity_without_loading_history() {
        let mut sessions = SessionsOverlay::loading(1, "open");
        sessions.finish_loading(
            1,
            vec![listed(
                "2026-10-02T08-41-00-long-session-identifier",
                "Long",
                1,
            )],
        );
        sessions.details = Some(0);

        let (buffer, area) = render(&sessions, 40, 12);
        let text = rows(&buffer, area).join("");
        assert!(text.contains("Session ID"), "{text}");
        assert!(text.contains("long-session"), "{text}");
    }
}
