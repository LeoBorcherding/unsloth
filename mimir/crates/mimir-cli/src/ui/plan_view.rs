use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Alignment,
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    app::App,
    plan::{DEFAULT_PLAN_BODY, PlanDocument, PlanSection, slug_for_prompt},
    state::PlanState,
};

use super::{
    layout::pad_to_width,
    markdown,
    theme::{ACCENT, APP_BG, BLUE, MUTED_TEXT, SUBTLE_TEXT, TEXT},
    transcript::visible_transcript_lines,
};

const HEADER_HEIGHT: u16 = 3;
const FOOTER_HEIGHT: u16 = 1;

pub(super) struct PreparedPlanView {
    area: Rect,
    layout: PlanLayout,
    body_lines: Vec<Line<'static>>,
    scroll_offset: u16,
}

pub(super) fn prepare_plan_view(app: &mut App, area: Rect) -> PreparedPlanView {
    let layout = plan_layout(area);
    let body_lines = body_lines(app, layout.body.width);
    app.state
        .plan
        .update_scroll_dimensions(body_lines.len(), layout.body.height);
    let scroll_offset = app
        .state
        .plan
        .scroll_offset_for_dimensions(body_lines.len(), layout.body.height);
    PreparedPlanView {
        area,
        layout,
        body_lines,
        scroll_offset,
    }
}

pub(super) fn prepare_plan_view_readonly(app: &App, area: Rect) -> PreparedPlanView {
    let layout = plan_layout(area);
    let body_lines = body_lines(app, layout.body.width);
    let scroll_offset = app
        .state
        .plan
        .scroll_offset_for_dimensions(body_lines.len(), layout.body.height);
    PreparedPlanView {
        area,
        layout,
        body_lines,
        scroll_offset,
    }
}

pub(super) fn render_plan_view(app: &App, prepared: &PreparedPlanView, buf: &mut Buffer) {
    render_plan_view_parts(
        app,
        prepared.area,
        prepared.layout,
        &prepared.body_lines,
        prepared.scroll_offset,
        buf,
    );
}

pub(crate) fn tab_at(plan: &PlanState, area: Rect, column: u16, row: u16) -> Option<usize> {
    if row != area.y.saturating_add(1) || column < area.x {
        return None;
    }

    let document = plan.document()?;
    let relative_x = column.saturating_sub(area.x);
    tab_spans(document.sections.as_slice(), area.width)
        .into_iter()
        .find(|span| relative_x >= span.start && relative_x < span.end)
        .map(|span| span.index)
}

fn render_plan_view_parts(
    app: &App,
    area: Rect,
    layout: PlanLayout,
    body_lines: &[Line<'static>],
    scroll_offset: u16,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

    render_header(app, layout.header, buf);
    let visible_lines = visible_transcript_lines(body_lines, scroll_offset, layout.body.height);
    Paragraph::new(visible_lines)
        .style(Style::default().fg(TEXT).bg(APP_BG))
        .render(layout.body, buf);
    render_footer(layout.footer, buf);
}

#[derive(Debug, Clone, Copy)]
struct PlanLayout {
    header: Rect,
    body: Rect,
    footer: Rect,
}

fn plan_layout(area: Rect) -> PlanLayout {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(HEADER_HEIGHT.min(area.height)),
        Constraint::Min(1),
        Constraint::Length(FOOTER_HEIGHT.min(area.height)),
    ])
    .areas(area);

    PlanLayout {
        header,
        body,
        footer,
    }
}

fn render_header(app: &App, area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }

    let title = app.state.plan.document().map_or_else(
        || "Plan Mode".to_string(),
        |document| format!("Plan · {}", document_display_name(document)),
    );
    Paragraph::new(Line::from(Span::styled(
        title,
        Style::default()
            .fg(ACCENT)
            .bg(APP_BG)
            .add_modifier(Modifier::BOLD),
    )))
    .alignment(Alignment::Center)
    .render(Rect::new(area.x, area.y, area.width, 1), buf);

    if area.height > 1 {
        Paragraph::new(tab_line(app, area.width)).render(
            Rect::new(area.x, area.y.saturating_add(1), area.width, 1),
            buf,
        );
    }

    if area.height > 2 {
        Paragraph::new(Span::styled(
            "─".repeat(usize::from(area.width)),
            Style::default().fg(MUTED_TEXT).bg(APP_BG),
        ))
        .render(
            Rect::new(area.x, area.y.saturating_add(2), area.width, 1),
            buf,
        );
    }
}

fn tab_line(app: &App, width: u16) -> Line<'static> {
    let mut spans = Vec::new();
    let sections = app
        .state
        .plan
        .document()
        .map_or(&[] as &[PlanSection], |document| {
            document.sections.as_slice()
        });

    if sections.is_empty() {
        spans.push(Span::styled(
            "Waiting for the first plan proposal",
            Style::default().fg(SUBTLE_TEXT).bg(APP_BG),
        ));
        return Line::from(spans);
    }

    for span in tab_spans(sections, width) {
        let style = if span.index == app.state.plan.selected_tab() {
            Style::default()
                .fg(APP_BG)
                .bg(BLUE)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(MUTED_TEXT).bg(APP_BG)
        };
        spans.push(Span::styled(span.label, style));
        spans.push(Span::raw(" "));
    }
    Line::from(spans)
}

fn document_display_name(document: &PlanDocument) -> String {
    if let Some(proposal) = &document.proposal {
        let name = proposal.name.trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }

    let session_prefix = slug_for_prompt(&document.session_id);
    let scoped_prefix = format!("{session_prefix}-");
    let slug = document
        .slug
        .strip_prefix(&scoped_prefix)
        .unwrap_or(&document.slug);
    let slug = strip_leading_noise_tokens(slug).trim_matches('-');
    if slug.is_empty() {
        "plan".to_string()
    } else {
        slug.to_string()
    }
}

fn strip_leading_noise_tokens(slug: &str) -> &str {
    let mut start = 0usize;
    for token in slug.split('-') {
        if token.is_empty() {
            start = start.saturating_add(1);
            continue;
        }
        if !is_noise_slug_token(token) {
            break;
        }
        start = start.saturating_add(token.len()).saturating_add(1);
    }
    slug.get(start.min(slug.len())..).unwrap_or(slug)
}

fn is_noise_slug_token(token: &str) -> bool {
    let has_digit = token.chars().any(|ch| ch.is_ascii_digit());
    has_digit
        && token
            .chars()
            .all(|ch| ch.is_ascii_hexdigit() || matches!(ch, 't' | 'z'))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TabSpan {
    index: usize,
    start: u16,
    end: u16,
    label: String,
}

fn tab_spans(sections: &[PlanSection], width: u16) -> Vec<TabSpan> {
    let mut spans = Vec::new();
    let mut cursor = 0u16;
    for (index, section) in sections.iter().enumerate() {
        let label = format!(" {} ", section.title);
        let label_width = label.as_str().cell_width();
        let end = cursor.saturating_add(label_width);
        if end > width {
            break;
        }
        spans.push(TabSpan {
            index,
            start: cursor,
            end,
            label,
        });
        cursor = end.saturating_add(1);
    }
    spans
}

fn body_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let Some(document) = app.state.plan.document() else {
        return markdown::render_markdown(DEFAULT_PLAN_BODY, width);
    };
    let Some(section) = document.selected_section(app.state.plan.selected_tab()) else {
        return Vec::new();
    };
    render_section(section, width)
}

fn render_section(section: &PlanSection, width: u16) -> Vec<Line<'static>> {
    if section.body.is_empty() {
        Vec::new()
    } else {
        markdown::render_markdown(&section.body, width)
    }
}

fn render_footer(area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }

    let text = "Esc/b back · o path · s save · Tab/←/→ tabs";
    Paragraph::new(Span::styled(
        pad_to_width(text.to_string(), area.width),
        Style::default().fg(SUBTLE_TEXT).bg(APP_BG),
    ))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

#[cfg(test)]
mod tests {
    use ratatui::{
        buffer::{Buffer, CellWidth},
        layout::Rect,
    };

    use crate::{app::App, plan::PlanDocument};

    use super::*;

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    #[tokio::test]
    async fn plan_view_renders_tabs_and_footer() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            None,
            "# Requirements\nNeed it\n# Testing\nRun tests".to_string(),
        ));
        app.state.plan.open_view();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_plan_view(&mut app, area);
        render_plan_view(&app, &prepared, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("Plan · ship-feature"));
        assert!(text.contains("Requirements"));
        assert!(text.contains("Esc/b back"));
        assert_eq!(buffer[(1, 1)].fg, APP_BG);
        assert_eq!(buffer[(1, 1)].bg, BLUE);
        assert!(!row_text(&buffer, area, 10).contains("Esc/b back"));
        assert!(row_text(&buffer, area, 11).contains("Esc/b back"));
    }

    #[tokio::test]
    async fn plan_view_centers_clean_scoped_slug_title() {
        let mut app = App::new();
        let session_id = "2026-06-22T12:28:22.812Z-e64c2f61-f332-494a-8a50-14ad3832d1d6";
        app.state.plan.start_session(session_id);
        app.state.plan.set_document(PlanDocument::new(
            session_id.to_string(),
            "2026-06-22t12-28-22-812z-e64c2f61-f332-494a-8a50-14ad3832d1d6-mimir-subagents"
                .to_string(),
            "plan.md".into(),
            None,
            "# Requirements\nNeed it".to_string(),
        ));
        app.state.plan.open_view();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_plan_view(&mut app, area);
        render_plan_view(&app, &prepared, &mut buffer);

        let title = "Plan · mimir-subagents";
        let title_row = row_text(&buffer, area, 0);
        let start = title_row
            .find(title)
            .expect("clean plan title should render");

        assert_eq!(
            start,
            (usize::from(area.width).saturating_sub(usize::from(title.cell_width()))) / 2
        );
        assert!(!title_row.contains("2026"));
        assert!(!title_row.contains("e64c2f61"));
    }

    #[tokio::test]
    async fn plan_view_body_omits_repeated_tab_title() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state.plan.set_document(PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            None,
            "# Requirements\nNeed it\n# Technical Design\n## Technical Design\nUpdate Formatter"
                .to_string(),
        ));
        app.state.plan.select_tab(1);
        app.state.plan.open_view();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_plan_view(&mut app, area);
        render_plan_view(&app, &prepared, &mut buffer);

        let first_body_row = row_text(&buffer, area, 3);
        assert!(row_text(&buffer, area, 1).contains("Technical Design"));
        assert!(first_body_row.contains("Update Formatter"));
        assert!(!first_body_row.contains("Technical Design"));
    }
}
