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
    let lines = body_lines(
        app.goal_view().expect("goal view is open"),
        app.goal_timing(),
    );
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
        lines: body_lines(view, app.goal_timing()),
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
        format!("Goal · {}", crate::goal::phase_label(view.record().phase)),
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

fn body_lines(view: &GoalViewState, timing: Option<crate::goal::GoalTiming>) -> Vec<Line<'static>> {
    let record = view.record();
    let mut lines = vec![
        Line::from(Span::styled(
            record.objective.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(format!("Phase: {}", crate::goal::phase_label(record.phase))),
        Line::from(format!("Cause: {}", crate::goal::cause_label(record.cause))),
        Line::from(format!("Work turns: {}", record.work_rounds_started)),
        Line::from(format!(
            "Timing: {}",
            crate::goal::timing_status_label(record.requested_duration, timing)
        )),
    ];
    if let Some(reason) = &record.reason {
        lines.push(Line::from(format!("Reason: {reason}")));
    }
    if let Some(feedback) = &record.check_feedback
        && record.reason.as_ref() != Some(feedback)
    {
        lines.push(Line::from(format!("Completion feedback: {feedback}")));
    }
    if let Some(proposal) = &record.proposal {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Completion check",
            Style::default().fg(accent_color()),
        )));
        lines.push(Line::from(format!("Outcome: {}", proposal.outcome)));
        lines.push(Line::from(format!(
            "Verification: {}",
            proposal.verification
        )));
    }
    if let Some(completion) = &record.completion {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Completed",
            Style::default().fg(accent_color()),
        )));
        lines.push(Line::from(completion.outcome.clone()));
        lines.push(Line::from(format!(
            "Verification: {}",
            completion.verification
        )));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_goal_view_shows_semantic_lifecycle_details() {
        let view = GoalViewState::new(mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-view-detail"),
            revision: 5,
            objective: "Review the adapters".to_string(),
            phase: mimir_types::GoalPhase::Blocked,
            cause: mimir_types::GoalCause::Blocked,
            reason: Some("Needs credentials".to_string()),
            check_feedback: None,
            work_rounds_started: 2,
            proposal: None,
            completion: None,
            requested_duration: None,
        });

        let rendered = body_lines(&view, None)
            .into_iter()
            .map(|line| line.to_string())
            .collect::<Vec<_>>()
            .join("\n");

        assert!(rendered.contains("Phase: Blocked"));
        assert!(rendered.contains("Cause: Blocked"));
        assert!(rendered.contains("Work turns: 2"));
        assert!(rendered.contains("Timing: Unbounded"));
        assert!(rendered.contains("Reason: Needs credentials"));
        assert!(!rendered.to_ascii_lowercase().contains("revision"));
    }

    #[test]
    fn compact_goal_view_shows_live_remaining_time() {
        let view = GoalViewState::new(mimir_types::GoalRecord {
            id: mimir_types::GoalId::new("goal-view-timing"),
            revision: 1,
            objective: "Ship the fix".to_string(),
            phase: mimir_types::GoalPhase::Active,
            cause: mimir_types::GoalCause::Started,
            reason: None,
            check_feedback: None,
            work_rounds_started: 1,
            proposal: None,
            completion: None,
            requested_duration: mimir_types::GoalDuration::from_seconds(1_800),
        });

        let rendered = body_lines(
            &view,
            Some(crate::goal::GoalTiming::Remaining(
                std::time::Duration::from_secs(90),
            )),
        )
        .into_iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        assert!(rendered.contains("Timing: 1m remaining"));
    }
}
