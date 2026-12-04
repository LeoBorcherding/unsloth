//! `/agents` dialog rendering.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{AgentsOverlay, AgentsRunMode, AgentsSection};

use super::super::{
    layout::centered_rect,
    subagents::display_agent_name,
    theme::{accent_color, modal_bg, subtle_color, text_color, warning_color},
};
use super::shell::{
    DIALOG_SELECTION_SYMBOL, empty_list_line, key_hints, render_dialog_header, render_editor,
    render_modal_frame, render_selectable_list,
};

const DIALOG_WIDTH: u16 = 92;
const DIALOG_HEIGHT: u16 = 22;
const DEFINITION_LIST_HEIGHT: u16 = 5;

pub(super) fn render(
    agents: &AgentsOverlay,
    area: Rect,
    cursor_visible: bool,
    buffer: &mut Buffer,
) {
    let modal = centered_rect(area, DIALOG_WIDTH, DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buffer);
    let content_x = inner.x.saturating_add(2);
    let content_width = inner.width.saturating_sub(4);
    render_dialog_header(
        "Agents",
        Rect::new(content_x, inner.y, content_width, 1),
        buffer,
    );

    Paragraph::new(section_line(agents.section)).render(
        Rect::new(content_x, inner.y.saturating_add(2), content_width, 1),
        buffer,
    );
    let body = Rect::new(
        content_x,
        inner.y.saturating_add(4),
        content_width,
        inner.height.saturating_sub(5),
    );
    match agents.section {
        AgentsSection::Runs => render_runs(agents, body, cursor_visible, buffer),
        AgentsSection::Subagents => render_definitions(agents, body, buffer),
        AgentsSection::Settings => render_settings(agents, body, buffer),
    }
    let notice = match agents.section {
        AgentsSection::Runs => agents.run_notice().map(|notice| (notice, warning_color())),
        AgentsSection::Subagents if agents.is_busy() => Some((
            "The catalog can be refreshed when the session is idle".to_string(),
            subtle_color(),
        )),
        AgentsSection::Settings if agents.is_busy() => Some((
            "Settings can be changed when the session is idle".to_string(),
            subtle_color(),
        )),
        AgentsSection::Subagents | AgentsSection::Settings => None,
    };
    if let Some((notice, color)) = notice
        && body.height > 0
    {
        let line = Line::from(Span::styled(
            mimir_types::text::take_chars(&notice, usize::from(body.width)),
            Style::default().fg(color).bg(modal_bg()),
        ));
        Paragraph::new(line).render(
            Rect::new(body.x, body.bottom().saturating_sub(1), body.width, 1),
            buffer,
        );
    }

    Paragraph::new(key_hints(footer(agents), Style::default().bg(modal_bg()))).render(
        Rect::new(
            content_x,
            inner.bottom().saturating_sub(1),
            content_width,
            1,
        ),
        buffer,
    );
}

fn section_line(selected: AgentsSection) -> Line<'static> {
    let tabs = [
        (AgentsSection::Runs, "Runs"),
        (AgentsSection::Subagents, "Subagents"),
        (AgentsSection::Settings, "Settings"),
    ];
    let mut spans = Vec::new();
    for (index, (section, label)) in tabs.into_iter().enumerate() {
        if index > 0 {
            spans.push(Span::styled("   ", Style::default().bg(modal_bg())));
        }
        let style = if section == selected {
            Style::default()
                .fg(accent_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
        } else {
            Style::default().fg(subtle_color()).bg(modal_bg())
        };
        spans.push(Span::styled(label, style));
    }
    Line::from(spans)
}

fn render_runs(agents: &AgentsOverlay, area: Rect, cursor_visible: bool, buffer: &mut Buffer) {
    match &agents.run_mode {
        AgentsRunMode::List => {
            let runs = u16::try_from(agents.runs.len()).unwrap_or(u16::MAX);
            let list_height = area.height.min(runs.max(1)).min(6);
            let list_area = Rect::new(area.x, area.y, area.width, list_height);
            let rows = agents
                .runs
                .iter()
                .map(|run| {
                    let progress = crate::ui::subagents::time_progress_label(&run.presentation());
                    owned_row(
                        &format!(
                            "{}  {} · {} · {progress}",
                            display_agent_name(&run.agent),
                            run.description,
                            run.status.as_str(),
                        ),
                        row_width(area.width),
                    )
                })
                .collect();
            render_rows(
                rows,
                Some(agents.selected),
                "No subagent runs in this session",
                list_area,
                buffer,
            );
            if let Some(run) = agents.selected_run() {
                render_run_detail(run, area, list_area.bottom(), buffer);
            }
        }
        AgentsRunMode::Actions {
            run_id, selected, ..
        } => {
            render_run_identity(agents, run_id, area, buffer);
            let action_area = Rect::new(
                area.x,
                area.y.saturating_add(2),
                area.width,
                area.height.saturating_sub(2).min(2),
            );
            let rows = vec![
                owned_row("Send message", row_width(area.width)),
                owned_row("Stop run", row_width(area.width)),
            ];
            render_rows(rows, Some(selected.index()), "", action_area, buffer);
        }
        AgentsRunMode::Steering {
            run_id, message, ..
        } => {
            render_run_identity(agents, run_id, area, buffer);
            render_editor(
                message,
                Rect::new(
                    area.x,
                    area.y.saturating_add(2),
                    area.width,
                    area.height.saturating_sub(2).min(1),
                ),
                true,
                cursor_visible,
                Some("Guidance before start or at the next safe boundary"),
                buffer,
            );
        }
    }
}

/// The selected run's model, latest activity, usage, and identity below the list.
fn render_run_detail(
    run: &crate::subagents::runs::SubagentSnapshot,
    area: Rect,
    list_bottom: u16,
    buffer: &mut Buffer,
) {
    let detail_y = list_bottom.saturating_add(1);
    let activity_label = match run.status {
        crate::subagents::runs::SubagentRunStatus::Completed => "Result",
        crate::subagents::runs::SubagentRunStatus::Failed
        | crate::subagents::runs::SubagentRunStatus::Deadline => "Failure",
        _ => "Activity",
    };

    let detail = vec![
        detail_line(
            "Model",
            run.model.as_deref().unwrap_or("unknown (restored)"),
            area.width,
            false,
        ),
        detail_line(activity_label, &run.activity, area.width, false),
        detail_line(
            "Usage",
            &format!(
                "{} tokens · {} tools · {} turns",
                run.tokens, run.tool_uses, run.turns
            ),
            area.width,
            false,
        ),
        detail_line(
            "Run",
            &format!("{} · attempt {}", run.id, run.attempt),
            area.width,
            false,
        ),
    ];
    Paragraph::new(detail).render(
        Rect::new(
            area.x,
            detail_y,
            area.width,
            area.bottom().saturating_sub(detail_y),
        ),
        buffer,
    );
}

fn render_run_identity(agents: &AgentsOverlay, run_id: &str, area: Rect, buffer: &mut Buffer) {
    let label = agents.runs.iter().find(|run| run.id == run_id).map_or_else(
        || run_id.to_string(),
        |run| {
            format!(
                "{}  {} · {run_id}",
                display_agent_name(&run.agent),
                run.description
            )
        },
    );
    Paragraph::new(owned_row(&label, area.width)).render(
        Rect::new(area.x, area.y, area.width, area.height.min(1)),
        buffer,
    );
}

fn render_definitions(agents: &AgentsOverlay, area: Rect, buffer: &mut Buffer) {
    let catalog_rows = agents
        .definitions
        .len()
        .saturating_add(agents.catalog_warnings.len());
    let definition_rows = u16::try_from(catalog_rows).unwrap_or(u16::MAX);
    let list_height = DEFINITION_LIST_HEIGHT
        .min(definition_rows.max(1))
        .min(area.height.saturating_sub(4).max(1));
    let list_area = Rect::new(area.x, area.y, area.width, list_height);
    let mut rows = agents
        .definitions
        .iter()
        .map(|definition| {
            let origin = if definition.built_in {
                "built-in"
            } else {
                "custom"
            };
            let plan = if definition.plan_eligible {
                " · plan-eligible"
            } else {
                ""
            };
            let warning = if definition.warning.is_some() {
                " · warning"
            } else {
                ""
            };
            owned_row(
                &format!(
                    "{}  {} · {origin}{plan}{warning}",
                    definition.name, definition.description
                ),
                row_width(area.width),
            )
        })
        .collect::<Vec<_>>();
    rows.extend(
        agents
            .catalog_warnings
            .iter()
            .map(|warning| warning_row(warning, row_width(area.width))),
    );
    render_rows(
        rows,
        Some(agents.selected),
        "No subagent definitions loaded",
        list_area,
        buffer,
    );

    let detail_y = list_area.bottom().saturating_add(1);
    let detail_height = area.bottom().saturating_sub(detail_y);
    if detail_height == 0 {
        return;
    }
    let mut details = Vec::new();
    if let Some(definition) = agents.selected_definition() {
        details.push(detail_line(
            "Tools",
            &format!(
                "{} · {}",
                definition.effective_tools.len(),
                definition.effective_tools.join(", ")
            ),
            area.width,
            false,
        ));
        details.push(detail_line(
            "Source",
            definition.source.as_deref().unwrap_or("Mimir built-in"),
            area.width,
            false,
        ));
        if let Some(warning) = &definition.warning {
            details.push(detail_line("Warning", warning, area.width, true));
        }
    }
    if let Some(warning) = agents.selected_catalog_warning() {
        details.push(detail_line("Catalog warning", warning, area.width, true));
    }
    Paragraph::new(details).render(
        Rect::new(area.x, detail_y, area.width, detail_height),
        buffer,
    );
}

fn render_settings(agents: &AgentsOverlay, area: Rect, buffer: &mut Buffer) {
    let settings = &agents.settings;
    let rows = [
        format!("Widget  < {} >", settings.widget_mode.as_str()),
        format!("Concurrent runs  < {} >", settings.max_concurrent),
    ]
    .into_iter()
    .map(|row| owned_row(&row, row_width(area.width)))
    .collect();
    render_rows(rows, Some(agents.selected), "", area, buffer);
}

fn render_rows(
    rows: Vec<Line<'static>>,
    selected: Option<usize>,
    empty: &str,
    area: Rect,
    buffer: &mut Buffer,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    if rows.is_empty() {
        Paragraph::new(empty_list_line(empty, area.width)).render(area, buffer);
        return;
    }
    render_selectable_list(
        rows,
        selected,
        DIALOG_SELECTION_SYMBOL,
        area,
        Style::default().fg(text_color()).bg(modal_bg()),
        buffer,
    );
}

fn detail_line(label: &str, value: &str, width: u16, warning: bool) -> Line<'static> {
    let text = format!("{label}  {value}");
    let clipped = mimir_types::text::take_chars(&text, usize::from(width));
    Line::from(Span::styled(
        clipped,
        Style::default()
            .fg(if warning {
                warning_color()
            } else {
                text_color()
            })
            .bg(modal_bg()),
    ))
}

fn owned_row(text: &str, width: u16) -> Line<'static> {
    let clipped = mimir_types::text::take_chars(text, usize::from(width));
    Line::from(Span::styled(
        clipped,
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
}

fn warning_row(text: &str, width: u16) -> Line<'static> {
    let text = format!("Warning  {text}");
    let clipped = mimir_types::text::take_chars(&text, usize::from(width));
    Line::from(Span::styled(
        clipped,
        Style::default().fg(warning_color()).bg(modal_bg()),
    ))
}

const fn row_width(width: u16) -> u16 {
    width.saturating_sub(2)
}

fn footer(agents: &AgentsOverlay) -> &'static str {
    match (&agents.section, &agents.run_mode) {
        (AgentsSection::Runs, AgentsRunMode::Actions { .. }) => {
            "↑/↓ action · enter select · esc runs"
        }
        (AgentsSection::Runs, AgentsRunMode::Steering { .. }) => "enter send · esc cancel",
        (AgentsSection::Runs, AgentsRunMode::List) => "tab sections · enter run actions · esc back",
        (AgentsSection::Subagents, _) if agents.is_busy() => "tab sections · esc back",
        (AgentsSection::Subagents, _) => "tab sections · enter refresh catalog · esc back",
        (AgentsSection::Settings, _) if agents.is_busy() => "tab sections · ↑/↓ setting · esc back",
        (AgentsSection::Settings, _) => "tab sections · ↑/↓ setting · ←/→ change · esc back",
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use ratatui::{buffer::Buffer, layout::Rect};

    use super::super::shell::test_support::buffer_text;
    use super::*;
    use crate::{
        config::SubagentSettings,
        state::{AgentsAction, SubagentSetting},
        subagents::runs::{SubagentRunStatus, SubagentSnapshot, SubagentType},
    };

    fn running_agent() -> SubagentSnapshot {
        SubagentSnapshot {
            attempt: 1,
            id: "agent-123".to_string(),
            agent: "general-purpose".to_string(),
            model: None,
            description: "Refactor auth module".to_string(),

            continued: false,
            status: SubagentRunStatus::Running,
            background: true,
            parent_invocation_id: Some("call-1".to_string()),
            turns: 5,
            timeout: Some(Duration::from_mins(30)),
            remaining: Some(Duration::from_mins(15)),
            phase: "implement".to_string(),
            tool_uses: 4,
            tokens: 12_300,
            context_percent: 18.0,
            compactions: 0,
            elapsed: Duration::from_secs(12),
            activity: "editing files".to_string(),
        }
    }

    fn reviewer() -> SubagentType {
        SubagentType {
            name: "reviewer".to_string(),
            description: "Reviews focused changes".to_string(),
            plan_eligible: true,
            built_in: false,
            source: Some("/workspace/.mimir/agents/reviewer.md".to_string()),
            effective_tools: vec!["read_file".to_string(), "grep".to_string()],
            warning: Some("Requested model fell back to the parent".to_string()),
        }
    }

    fn overlay() -> AgentsOverlay {
        AgentsOverlay::new(
            vec![running_agent()],
            vec![reviewer()],
            vec!["bad.md: unknown tool".to_string()],
            SubagentSettings::default(),
        )
    }

    #[test]
    fn wide_catalog_renders_effective_configuration_and_warnings() {
        let area = Rect::new(0, 0, 120, 30);
        let mut buffer = Buffer::empty(area);
        let mut agents = overlay();
        agents.next_section();

        render(&agents, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("reviewer"));

        assert!(text.contains("plan-eligible"));
        assert!(!text.contains("anthropic/claude-sonnet-4"));
        assert!(text.contains("read_file, grep"));
        assert!(text.contains("/workspace/.mimir/agents/reviewer.md"));
        assert!(text.contains("bad.md: unknown tool"));
    }

    #[test]
    fn narrow_settings_render_all_controls_without_overflow() {
        let area = Rect::new(0, 0, 48, 16);
        let mut buffer = Buffer::empty(area);
        let mut agents = overlay();
        agents.previous_section();

        render(&agents, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("Widget"));
        assert!(text.contains("Concurrent runs"));
        assert!(!text.contains("Default timeout"));
    }

    #[test]
    fn run_list_labels_phase_and_remaining_time() {
        let area = Rect::new(0, 0, 120, 24);
        let mut buffer = Buffer::empty(area);
        let mut agents = overlay();

        let mut custom = running_agent();
        custom.id = "agent-custom".to_string();
        custom.agent = "explorer".to_string();
        custom.description = "Inspect custom flow".to_string();
        agents.runs.push(custom);

        render(&agents, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("implement"));
        assert!(text.contains("15m 00s left"));
        assert!(text.contains("General-purpose  Refactor auth module"));
        assert!(!text.contains("general-purpose  Refactor auth module"));
        assert!(text.contains("Explorer  Inspect custom flow"));
    }

    #[test]
    fn steering_editor_keeps_the_attempt_selected_before_refresh() {
        let mut agents = overlay();
        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('x'));
        let mut newer = agents.runs.clone();
        newer[0].attempt = 2;
        agents.refresh(newer, Vec::new(), Vec::new());
        assert!(matches!(
            agents.activate(),
            AgentsAction::Steer { attempt: 1, .. }
        ));
    }

    #[test]
    fn run_actions_open_steering_editor_and_submit_message() {
        let area = Rect::new(0, 0, 100, 24);
        let mut buffer = Buffer::empty(area);
        let mut agents = overlay();

        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('f'));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('o'));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('c'));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('u'));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('s'));
        render(&agents, area, true, &mut buffer);
        assert!(buffer_text(&buffer).contains("focus"));

        assert!(matches!(
            agents.activate(),
            AgentsAction::Steer { run_id, attempt, message }
                if run_id == "agent-123" && attempt == 1 && message == "focus"
        ));
    }

    #[test]
    fn run_action_menu_can_stop_selected_run() {
        let mut agents = overlay();

        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.select_next();

        assert!(matches!(
            agents.activate(),
            AgentsAction::Stop { run_id, attempt: 1 } if run_id == "agent-123"
        ));
    }

    #[test]
    fn queued_run_offers_guidance_and_stop() {
        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);
        let mut agents = overlay();
        agents.runs[0].status = SubagentRunStatus::Queued;

        assert!(matches!(agents.activate(), AgentsAction::None));
        render(&agents, area, true, &mut buffer);
        let text = buffer_text(&buffer);
        assert!(text.contains("Stop run"));
        assert!(text.contains("Send message"));
        agents.select_next();
        assert!(matches!(
            agents.activate(),
            AgentsAction::Stop { run_id, attempt: 1 } if run_id == "agent-123"
        ));
    }

    #[test]
    fn queued_guidance_can_be_submitted_but_terminal_runs_have_no_actions() {
        let mut agents = overlay();
        agents.runs[0].status = SubagentRunStatus::Queued;
        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('x'));
        assert!(
            matches!(agents.activate(), AgentsAction::Steer { run_id, attempt, message }
            if run_id == "agent-123" && attempt == 1 && message == "x")
        );
        agents.finish_run_action(Ok(()));
        assert!(matches!(agents.run_mode, AgentsRunMode::List));
        agents.runs[0].status = SubagentRunStatus::Completed;
        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.run_mode, AgentsRunMode::List));
    }

    #[test]
    fn ended_attempts_close_actions_but_keep_an_undelivered_draft() {
        let area = Rect::new(0, 0, 120, 30);
        let mut agents = overlay();
        let mut continued = agents.runs.clone();
        continued[0].attempt = 2;

        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.refresh(continued.clone(), Vec::new(), Vec::new());
        assert!(matches!(agents.run_mode, AgentsRunMode::List));

        agents.refresh(vec![running_agent()], Vec::new(), Vec::new());
        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.activate(), AgentsAction::None));
        agents.apply_message_edit(crate::state::TextEdit::plain_char('x'));
        let mut finished = vec![running_agent()];
        finished[0].status = SubagentRunStatus::Completed;
        agents.refresh(finished, Vec::new(), Vec::new());
        let mut buffer = Buffer::empty(area);
        render(&agents, area, true, &mut buffer);
        let text = buffer_text(&buffer);
        assert!(text.contains("Attempt 1 of agent-123 has ended"), "{text}");

        // A refusal keeps the draft and says why until the next key.
        assert!(matches!(
            agents.activate(),
            AgentsAction::Steer { attempt: 1, .. }
        ));
        agents.finish_run_action(Err(
            "Guidance not sent: attempt 1 is already completed".into()
        ));
        assert!(matches!(
            &agents.run_mode,
            AgentsRunMode::Steering { message, .. } if message.text() == "x"
        ));
        let mut buffer = Buffer::empty(area);
        render(&agents, area, true, &mut buffer);
        assert!(buffer_text(&buffer).contains("Guidance not sent: attempt 1 is already completed"));
        agents.clear_notice();

        // Backing out of an ended attempt skips its stale action menu.
        assert!(agents.back());
        assert!(matches!(agents.run_mode, AgentsRunMode::List));
    }

    #[test]
    fn busy_dialog_keeps_run_actions_but_holds_catalog_and_settings_changes() {
        let area = Rect::new(0, 0, 120, 30);
        let mut agents = overlay();
        assert!(agents.set_busy(true));
        assert!(!agents.set_busy(true));

        agents.next_section();
        assert!(matches!(agents.activate(), AgentsAction::None));
        let mut buffer = Buffer::empty(area);
        render(&agents, area, true, &mut buffer);
        let text = buffer_text(&buffer);
        assert!(
            text.contains("refreshed when the session is idle"),
            "{text}"
        );
        assert!(!text.contains("enter refresh catalog"), "{text}");

        agents.next_section();
        for action in [
            agents.activate(),
            agents.increase_selected_setting(),
            agents.decrease_selected_setting(),
        ] {
            assert!(matches!(action, AgentsAction::None));
        }
        assert_eq!(agents.settings, SubagentSettings::default());
        let mut buffer = Buffer::empty(area);
        render(&agents, area, true, &mut buffer);
        let text = buffer_text(&buffer);
        assert!(text.contains("changed when the session is idle"), "{text}");
        assert!(!text.contains("←/→ change"), "{text}");

        agents.next_section();
        assert!(matches!(agents.activate(), AgentsAction::None));
        assert!(matches!(agents.run_mode, AgentsRunMode::Actions { .. }));
        agents.select_next();
        assert!(matches!(
            agents.activate(),
            AgentsAction::Stop { run_id, attempt: 1 } if run_id == "agent-123"
        ));

        assert!(agents.set_busy(false));
        agents.previous_section();
        assert!(matches!(
            agents.activate(),
            AgentsAction::SetSettings { .. }
        ));
    }

    #[test]
    fn settings_action_updates_the_selected_persisted_value() {
        let mut agents = overlay();
        agents.previous_section();
        agents.select_next();

        assert!(matches!(
            agents.activate(),
            AgentsAction::SetSettings { settings, changed }
                if changed == SubagentSetting::MaxConcurrent
                    && settings.max_concurrent == 8
        ));
    }
}
