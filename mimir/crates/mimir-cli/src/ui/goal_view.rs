use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{app::App, goal::GoalViewState};

use super::{
    layout::pad_to_width,
    theme::{accent_color, app_bg, subtle_color, text_color},
};

pub(super) struct PreparedGoalView {
    area: Rect,
    header: Rect,
    body: Rect,
    footer: Rect,
    lines: Vec<Line<'static>>,
    scroll: usize,
}

pub(super) fn prepare(app: &mut App, area: Rect) -> PreparedGoalView {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(2.min(area.height)),
        Constraint::Min(1),
        Constraint::Length(1.min(area.height)),
    ])
    .areas(area);
    let lines = body_lines(app.goal_view().expect("goal view is open"));
    app.goal_view_mut()
        .expect("goal view is open")
        .update_scroll_dimensions(lines.len(), body.height);
    let scroll = app.goal_view().expect("goal view is open").scroll_offset();
    PreparedGoalView {
        area,
        header,
        body,
        footer,
        lines,
        scroll,
    }
}

pub(super) fn prepare_readonly(app: &App, area: Rect) -> PreparedGoalView {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(2.min(area.height)),
        Constraint::Min(1),
        Constraint::Length(1.min(area.height)),
    ])
    .areas(area);
    let view = app.goal_view().expect("goal view is open");
    PreparedGoalView {
        area,
        header,
        body,
        footer,
        lines: body_lines(view),
        scroll: view.scroll_offset(),
    }
}

pub(super) fn render(app: &App, prepared: &PreparedGoalView, buf: &mut Buffer) {
    let view = app.goal_view().expect("goal view is open");
    buf.set_style(
        prepared.area,
        Style::default().fg(text_color()).bg(app_bg()),
    );
    Paragraph::new(Line::from(Span::styled(
        format!("Goal · {:?}", view.record().phase),
        Style::default()
            .fg(accent_color())
            .bg(app_bg())
            .add_modifier(Modifier::BOLD),
    )))
    .alignment(Alignment::Center)
    .render(
        Rect::new(
            prepared.header.x,
            prepared.header.y,
            prepared.header.width,
            1,
        ),
        buf,
    );

    let start = prepared.scroll.min(prepared.lines.len());
    let end = start
        .saturating_add(usize::from(prepared.body.height) + 2)
        .min(prepared.lines.len());
    Paragraph::new(prepared.lines[start..end].to_vec())
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(prepared.body, buf);

    let actions = view
        .actions()
        .iter()
        .enumerate()
        .map(|(index, action)| {
            if index == view.selected_action() {
                format!("[{}]", action.label())
            } else {
                action.label().to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" · ");
    let footer = if actions.is_empty() {
        "Esc close · ↑/↓ scroll".to_string()
    } else {
        format!("Esc close · ↑/↓ scroll/select · Enter · {actions}")
    };
    Paragraph::new(Span::styled(
        pad_to_width(footer, prepared.footer.width),
        Style::default().fg(subtle_color()).bg(app_bg()),
    ))
    .render(prepared.footer, buf);
}

fn body_lines(view: &GoalViewState) -> Vec<Line<'static>> {
    let record = view.record();
    let mut lines = vec![
        Line::from(Span::styled(
            record.objective.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(format!(
            "Phase: {:?} · revision {} · round {}",
            record.phase, record.revision, record.work_rounds_started
        )),
    ];
    if let Some(reason) = record.last_stop_reason {
        lines.push(Line::from(format!("Stop reason: {reason:?}")));
    }
    if !record.checkpoint.is_empty() {
        lines.push(Line::from(format!("Checkpoint: {}", record.checkpoint)));
    }
    if let Some(blocker) = &record.blocker {
        lines.push(Line::from(format!("Blocked: {blocker}")));
    }
    if let Some(completion) = &record.completion {
        lines.push(Line::from(format!("Completed: {}", completion.summary)));
    }
    if !record.pending_amendments.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Pending amendments",
            Style::default().fg(accent_color()),
        )));
        lines.extend(
            record
                .pending_amendments
                .iter()
                .map(|item| Line::from(format!("• {}", item.text))),
        );
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Acceptance",
        Style::default().fg(accent_color()),
    )));
    if record.acceptance.is_empty() {
        lines.push(Line::from("○ Awaiting classification"));
    }
    for item in &record.acceptance {
        let marker = if item.status == mimir_types::AcceptanceStatus::Met {
            "✓"
        } else {
            "○"
        };
        lines.push(Line::from(format!("{marker} {}", item.text)));
        if let Some(evidence) = &item.evidence {
            lines.push(Line::from(format!("   {evidence}")));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Steps",
        Style::default().fg(accent_color()),
    )));
    if let Some(plan) = &record.plan {
        lines.push(Line::from(format!("{:?}", plan.kind)));
        for step in &plan.steps {
            let marker = match step.status {
                mimir_types::DeliveryStepStatus::Done => "✓",
                mimir_types::DeliveryStepStatus::InProgress => "•",
                mimir_types::DeliveryStepStatus::Pending => "○",
            };
            lines.push(Line::from(format!("{marker} {}", step.text)));
        }
    } else {
        lines.push(Line::from("○ Awaiting classification"));
    }
    lines
}
