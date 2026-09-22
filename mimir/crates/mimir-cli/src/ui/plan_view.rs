use std::sync::Arc;

use crate::ui::hyperlink::{self, LineLinks, LinkedLine};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Alignment,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{app::App, plan::PlanSection, state::PlanState};

use super::{
    layout::pad_to_width,
    markdown,
    theme::{accent_color, app_bg, muted_color, plan_tab_bg, subtle_color, text_color},
};

const HEADER_HEIGHT: u16 = 3;
const FOOTER_HEIGHT: u16 = 1;

const PLAN_VIEW_OVERSCAN_ROWS: usize = 2;

/// The selected section only; `PlanState` releases it when its source or tab changes.
#[derive(Debug, Clone)]
pub(crate) struct PlanViewBody {
    width: u16,
    theme_revision: u64,
    lines: Arc<[LinkedLine]>,
}

pub(super) struct PreparedPlanView {
    area: Rect,
    layout: PlanLayout,
    body_lines: Arc<[LinkedLine]>,
    scroll_offset: usize,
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
    tab_spans(
        document.sections.as_slice(),
        area.width,
        plan.selected_tab(),
    )
    .into_iter()
    .find(|span| relative_x >= span.start && relative_x < span.end)
    .map(|span| span.index)
}

fn render_plan_view_parts(
    app: &App,
    area: Rect,
    layout: PlanLayout,
    body_lines: &[LinkedLine],
    scroll_offset: usize,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));

    render_header(app, layout.header, buf);
    let visible_lines = visible_plan_lines(body_lines, scroll_offset, layout.body.height);
    let annotations = visible_lines
        .iter()
        .enumerate()
        .filter(|(_, line)| !line.annotations.is_empty())
        .map(|(row, line)| LineLinks {
            row,
            annotations: line.annotations.clone(),
        })
        .collect::<Vec<_>>();
    let lines = visible_lines
        .into_iter()
        .map(|line| line.line)
        .collect::<Vec<_>>();
    Paragraph::new(lines.clone())
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(layout.body, buf);
    if hyperlink::enabled() {
        hyperlink::mark_links(buf, layout.body, &lines, &annotations);
    }
    render_footer(layout.footer, buf);
}

fn visible_plan_lines(
    lines: &[LinkedLine],
    scroll_offset: usize,
    viewport_height: u16,
) -> Vec<LinkedLine> {
    if viewport_height == 0 {
        return Vec::new();
    }

    let start = scroll_offset.min(lines.len());
    let visible_len = usize::from(viewport_height).saturating_add(PLAN_VIEW_OVERSCAN_ROWS);
    let end = start.saturating_add(visible_len).min(lines.len());
    lines[start..end].to_vec()
}

#[derive(Debug, Clone, Copy)]
struct PlanLayout {
    header: Rect,
    body: Rect,
    footer: Rect,
}

fn plan_layout(area: Rect) -> PlanLayout {
    let rect = mimir_plugin::SceneRect {
        x: area.x,
        y: area.y,
        width: area.width,
        height: area.height,
    };
    let [header, body, footer] = mimir_plugin::split_viewport(rect, HEADER_HEIGHT, FOOTER_HEIGHT)
        .map(|rect| Rect::new(rect.x, rect.y, rect.width, rect.height));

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
        |document| format!("Plan · {}", document.display_name()),
    );
    Paragraph::new(Line::from(Span::styled(
        title,
        Style::default()
            .fg(accent_color())
            .bg(app_bg())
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
            Style::default().fg(muted_color()).bg(app_bg()),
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
            "No submitted plan yet",
            Style::default().fg(subtle_color()).bg(app_bg()),
        ));
        return Line::from(spans);
    }

    for span in tab_spans(sections, width, app.state.plan.selected_tab()) {
        let style = if span.index == app.state.plan.selected_tab() {
            Style::default()
                .fg(text_color())
                .bg(plan_tab_bg())
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(text_color()).bg(app_bg())
        };
        spans.push(Span::styled(span.label, style));
        spans.push(Span::raw(" "));
    }
    Line::from(spans)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TabSpan {
    index: usize,
    start: u16,
    end: u16,
    label: String,
}

fn tab_spans(sections: &[PlanSection], width: u16, selected: usize) -> Vec<TabSpan> {
    let labels = sections
        .iter()
        .map(|section| format!(" {} ", section.title))
        .collect::<Vec<_>>();
    let widths = labels
        .iter()
        .map(|label| label.as_str().cell_width())
        .collect::<Vec<_>>();
    mimir_plugin::tab_positions(&widths, width, selected)
        .into_iter()
        .map(|position| TabSpan {
            index: position.index,
            start: position.start,
            end: position.start.saturating_add(position.width),
            label: super::text::width::truncate_to_width(
                &labels[position.index],
                usize::from(position.width),
            ),
        })
        .collect()
}

fn body_lines(app: &App, width: u16) -> Arc<[LinkedLine]> {
    let plan = &app.state.plan;
    let Some(document) = plan.document() else {
        return vec![
            Line::from(Span::styled(
                "No submitted plan yet",
                Style::default().fg(subtle_color()).bg(app_bg()),
            ))
            .into(),
        ]
        .into();
    };
    let Some(section) = document.selected_section(plan.selected_tab()) else {
        return Arc::default();
    };
    let revision = super::theme::theme_revision();
    let mut cached = plan.rendered_section.borrow_mut();
    if let Some(body) = cached.as_ref()
        && body.width == width
        && body.theme_revision == revision
    {
        return Arc::clone(&body.lines);
    }
    // Release the old width/theme before allocating its replacement.
    *cached = None;
    let lines: Arc<[LinkedLine]> = render_section(section, width).into();
    *cached = Some(PlanViewBody {
        width,
        theme_revision: revision,
        lines: Arc::clone(&lines),
    });
    lines
}

#[cfg(test)]
thread_local! {
    static SECTION_RENDERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn render_section(section: &PlanSection, width: u16) -> Vec<LinkedLine> {
    #[cfg(test)]
    SECTION_RENDERS.set(SECTION_RENDERS.get() + 1);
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

    let text = "Back to the chat Ctrl+P · Tab/←/→ tabs";
    Paragraph::new(Span::styled(
        pad_to_width(text.to_string(), area.width),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use crate::{app::App, plan::PlanDocument};

    use super::*;

    fn test_document(
        session_id: &str,
        id: &str,
        proposal: mimir_types::PlanProposal,
    ) -> PlanDocument {
        PlanDocument::from_proposal(
            session_id.into(),
            mimir_types::PlanArtifactIdentity::new(id, id, proposal.name.clone()),
            "plan.md".into(),
            None,
            String::new(),
            proposal,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn selected_plan_body_reuses_rendering_on_prepare_and_scroll() {
        let mut app = App::new();
        app.state.plan.set_document(test_document(
            app.session_id(),
            "plan",
            mimir_types::PlanProposal {
                tabs: vec![
                    mimir_types::PlanTab {
                        title: "One".into(),
                        body: "```rust\nfn example() {}\n```\n[link](https://example.com)".into(),
                    },
                    mimir_types::PlanTab {
                        title: "Two".into(),
                        body: "Other".into(),
                    },
                ],
                ..crate::plan::tests::proposal("Plan")
            },
        ));
        let area = Rect::new(0, 0, 80, 24);
        let first = prepare_plan_view(&mut app, area);
        let renders = SECTION_RENDERS.get();
        app.state.plan.scroll_down(1);
        let repeated = prepare_plan_view(&mut app, area);
        assert_eq!(first.body_lines, repeated.body_lines);
        assert_eq!(
            SECTION_RENDERS.get(),
            renders,
            "unchanged selected section rendered again"
        );
        assert!(Arc::ptr_eq(&first.body_lines, &repeated.body_lines));
        let old = Arc::downgrade(&first.body_lines);
        drop(first);
        drop(repeated);
        for (width, theme_name) in [
            (24, "github-light"),
            (80, super::super::theme::DEFAULT_THEME_NAME),
        ] {
            super::super::theme::set_active_theme(theme_name).unwrap();
            let prepared = prepare_plan_view(&mut app, Rect::new(0, 0, width, 24));
            let section = app
                .state
                .plan
                .document()
                .unwrap()
                .selected_section(0)
                .unwrap();
            assert_eq!(prepared.body_lines.as_ref(), render_section(section, width));
        }
        assert!(old.upgrade().is_none(), "old width/theme body retained");
        let selected = prepare_plan_view(&mut app, area);
        let old = Arc::downgrade(&selected.body_lines);
        drop(selected);
        app.state.plan.select_tab(1);
        assert!(old.upgrade().is_none(), "old tab body retained");
        let other = prepare_plan_view(&mut app, area);
        assert_eq!(
            other.body_lines.as_ref(),
            render_section(
                app.state
                    .plan
                    .document()
                    .unwrap()
                    .selected_section(1)
                    .unwrap(),
                80
            )
        );
        drop(other);
        app.state.plan.set_document(test_document(
            app.session_id(),
            "changed",
            crate::plan::tests::proposal("Changed"),
        ));
        assert!(app.state.plan.rendered_section.borrow().is_none());
        let changed = prepare_plan_view(&mut app, area);
        assert_eq!(
            changed.body_lines.as_ref(),
            render_section(
                app.state
                    .plan
                    .document()
                    .unwrap()
                    .selected_section(app.state.plan.selected_tab())
                    .unwrap(),
                80
            )
        );
        let old = Arc::downgrade(&changed.body_lines);
        drop(changed);
        app.state.plan.start_session("different-session");
        assert!(old.upgrade().is_none(), "old session body retained");
    }

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    #[tokio::test]
    async fn plan_view_renders_tabs_and_footer() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state.plan.set_document(test_document(
            "session-a",
            "ship-feature",
            crate::plan::tests::proposal("ship-feature"),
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
        assert!(text.contains("Back to the chat Ctrl+P"));
        assert_eq!(buffer[(1, 1)].fg, text_color());
        assert_eq!(buffer[(1, 1)].bg, plan_tab_bg());
        assert_eq!(buffer[(16, 1)].fg, text_color());
        assert_eq!(buffer[(16, 1)].bg, app_bg());
        assert!(!row_text(&buffer, area, 10).contains("Back to the chat Ctrl+P"));
        assert!(row_text(&buffer, area, 11).contains("Back to the chat Ctrl+P"));
    }

    #[tokio::test]
    async fn plan_view_body_omits_repeated_tab_title() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        let mut proposal = crate::plan::tests::proposal("ship-feature");
        proposal.tabs.push(mimir_types::PlanTab {
            title: "Technical Design".into(),
            body: "## Technical Design\nUpdate Formatter".into(),
        });
        app.state
            .plan
            .set_document(test_document("session-a", "ship-feature", proposal));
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
