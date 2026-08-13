//! Compact active-subagent widget rendered above the prompt.
// Rust guideline compliant 2026-02-21

use cersei_types::SubagentRunPresentation;
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    app::App,
    config::AgentWidgetMode,
    subagents::runs::{SubagentSnapshot, SubagentStatus},
};

use super::{
    text::width::{truncate_to_width, truncate_to_width_with_ellipsis},
    theme::{accent_color, muted_color, text_color},
};

const MAX_WIDGET_HEIGHT: u16 = 8;
const MIN_TERMINAL_HEIGHT: u16 = 12;
// Preserve room for transcript, composer panel, help, and optional task status.
const RESERVED_NON_WIDGET_HEIGHT: u16 = 9;
const MIN_AGENT_LABEL_WIDTH: usize = 6;
const COMFORTABLE_AGENT_LABEL_WIDTH: usize = 32;
const MIN_TRUNCATED_METRICS_WIDTH: usize = 12;
// Less space would show only truncation dots instead of a recognizable description.
const MIN_DESCRIPTION_WIDTH: usize = 4;

// Terminal outcomes remain visible long enough for a 60 FPS frame to render them.
const TERMINAL_ROW_RETENTION: std::time::Duration = std::time::Duration::from_secs(2);
// Keep requesting frames briefly after expiry so the final row is cleared.
const TERMINAL_EXPIRY_REDRAW_GRACE: std::time::Duration = std::time::Duration::from_millis(32);

#[derive(Debug, Clone)]
pub(super) struct PreparedAgentsWidget {
    snapshots: Vec<SubagentSnapshot>,
    height: u16,
}

impl PreparedAgentsWidget {
    pub(super) const fn height(&self) -> u16 {
        self.height
    }

    pub(super) fn render(&self, area: Option<Rect>, buffer: &mut Buffer) {
        let Some(area) = area.filter(|area| area.width > 0 && area.height > 0) else {
            return;
        };
        render_snapshots(&self.snapshots, area, buffer);
    }
}

pub(super) fn prepare(app: &App, terminal: Rect) -> Option<PreparedAgentsWidget> {
    if !widget_surface_available(app, terminal) {
        return None;
    }
    let snapshots = visible_widget_snapshots(app, TERMINAL_ROW_RETENTION);
    let references = snapshots.iter().collect::<Vec<_>>();
    let height = widget_height(&references, terminal.height)?;
    Some(PreparedAgentsWidget { snapshots, height })
}

#[cfg(test)]
pub(crate) fn rendered_text_for_test(app: &App, width: u16, terminal_height: u16) -> String {
    let terminal = Rect::new(0, 0, width, terminal_height);
    let Some(widget) = prepare(app, terminal) else {
        return String::new();
    };
    let area = Rect::new(0, 0, width, widget.height());
    let mut buffer = Buffer::empty(area);
    widget.render(Some(area), &mut buffer);
    let mut rendered = String::new();
    for row in area.top()..area.bottom() {
        for column in area.left()..area.right() {
            rendered.push_str(buffer[(column, row)].symbol());
        }
    }
    rendered
}

fn render_snapshots(snapshots: &[SubagentSnapshot], area: Rect, buffer: &mut Buffer) {
    let snapshots = snapshots.iter().collect::<Vec<_>>();
    let visible = visible_snapshots(&snapshots, area.height);
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Queued)
        .count();
    let visible_running = visible
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Running)
        .count();
    let visible_terminal = visible
        .iter()
        .filter(|snapshot| snapshot.status.is_terminal())
        .count();
    let hidden_running = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Running)
        .count()
        .saturating_sub(visible_running);
    let hidden_terminal = snapshots
        .iter()
        .filter(|snapshot| snapshot.status.is_terminal())
        .count()
        .saturating_sub(visible_terminal);
    let has_tail = queued > 0 || hidden_running > 0 || hidden_terminal > 0;

    let title = truncate_to_width("● Agents", usize::from(area.width));
    let mut lines = vec![Line::from(Span::styled(
        title,
        Style::default()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD),
    ))];
    let visible_len = visible.len();
    for (index, snapshot) in visible.into_iter().enumerate() {
        let has_following_item = index + 1 < visible_len || has_tail;
        let connector = if has_following_item {
            "├─"
        } else {
            "└─"
        };
        if snapshot.status == SubagentStatus::Running {
            lines.push(run_summary_line(
                snapshot,
                connector,
                usize::from(area.width),
            ));
            lines.push(activity_line(
                snapshot,
                has_following_item,
                usize::from(area.width),
            ));
        } else {
            lines.push(terminal_summary_line(
                snapshot,
                connector,
                usize::from(area.width),
            ));
        }
    }
    if has_tail && lines.len() < usize::from(area.height) {
        let summary = tail_summary(hidden_running, hidden_terminal, queued);
        let connector = "└─ ";
        let connector_width = usize::from(connector.cell_width());
        let width = usize::from(area.width);
        if connector_width >= width {
            lines.push(Line::from(Span::styled(
                truncate_to_width(connector, width),
                Style::default().fg(accent_color()),
            )));
        } else {
            lines.push(Line::from(vec![
                Span::styled(connector, Style::default().fg(accent_color())),
                Span::styled(
                    truncate_to_width_with_ellipsis(
                        &summary,
                        width.saturating_sub(connector_width),
                    ),
                    Style::default().fg(muted_color()),
                ),
            ]));
        }
    }
    Paragraph::new(lines).render(area, buffer);
}

fn widget_height(snapshots: &[&SubagentSnapshot], terminal_height: u16) -> Option<u16> {
    let running = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Running)
        .count();
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Queued)
        .count();
    let terminal = snapshots
        .iter()
        .filter(|snapshot| snapshot.status.is_terminal())
        .count();
    if running == 0 && queued == 0 && terminal == 0 {
        return None;
    }
    let desired_rows = 1usize
        .saturating_add(running.saturating_mul(2))
        .saturating_add(terminal)
        .saturating_add(usize::from(queued > 0));
    let available_height = terminal_height
        .saturating_sub(RESERVED_NON_WIDGET_HEIGHT)
        .min(MAX_WIDGET_HEIGHT);
    Some(
        u16::try_from(desired_rows)
            .unwrap_or(MAX_WIDGET_HEIGHT)
            .min(available_height),
    )
}

fn visible_snapshots<'a>(
    snapshots: &[&'a SubagentSnapshot],
    height: u16,
) -> Vec<&'a SubagentSnapshot> {
    let queued = snapshots
        .iter()
        .filter(|snapshot| snapshot.status == SubagentStatus::Queued)
        .count();
    let displayable = snapshots
        .iter()
        .copied()
        .filter(|snapshot| snapshot.status != SubagentStatus::Queued)
        .collect::<Vec<_>>();
    let available_content_rows = usize::from(height.saturating_sub(1));
    let required_rows = displayable
        .iter()
        .map(|snapshot| usize::from(snapshot.status == SubagentStatus::Running) + 1)
        .sum::<usize>();
    let needs_tail = queued > 0 || required_rows > available_content_rows;
    let content_capacity = available_content_rows.saturating_sub(usize::from(needs_tail));
    let mut used_rows = 0usize;
    displayable
        .into_iter()
        .filter(|snapshot| {
            let rows = usize::from(snapshot.status == SubagentStatus::Running) + 1;
            if used_rows.saturating_add(rows) > content_capacity {
                return false;
            }
            used_rows = used_rows.saturating_add(rows);
            true
        })
        .collect()
}

fn visible_widget_snapshots(
    app: &App,
    terminal_retention: std::time::Duration,
) -> Vec<SubagentSnapshot> {
    let Some(scope) = widget_scope(app.subagent_widget_mode()) else {
        return Vec::new();
    };
    app.subagents
        .query_live(crate::subagents::runs::SubagentLiveQuery::snapshots(
            scope,
            terminal_retention,
        ))
        .snapshots
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct WidgetVisibility {
    visible_ids: Vec<String>,
    pub(crate) animation_active: bool,
}

impl WidgetVisibility {
    pub(crate) fn shows(&self, run_id: &str) -> bool {
        self.visible_ids.iter().any(|visible| visible == run_id)
    }
}

pub(crate) fn tick_snapshots(
    app: &App,
    terminal: Option<Rect>,
) -> (Vec<SubagentSnapshot>, WidgetVisibility) {
    use crate::subagents::runs::{SubagentLiveQuery, SubagentRunScope};

    let widget_terminal = terminal.filter(|terminal| widget_surface_available(app, *terminal));
    let widget_scope = widget_terminal.and_then(|_| widget_scope(app.subagent_widget_mode()));
    // Inline foreground tools need one terminal snapshot even when the widget is hidden or
    // scoped to background runs; otherwise parallel siblings leave a stale running row.
    let snapshot_retention = TERMINAL_ROW_RETENTION;
    let mut query = SubagentLiveQuery::snapshots(SubagentRunScope::All, snapshot_retention);
    if let Some(scope) = widget_scope {
        query = query.with_presence(
            scope,
            TERMINAL_ROW_RETENTION,
            TERMINAL_ROW_RETENTION.saturating_add(TERMINAL_EXPIRY_REDRAW_GRACE),
        );
    }
    let result = app.subagents.query_live(query);
    let visible_ids = widget_terminal
        .and_then(|terminal| {
            let snapshots = result
                .snapshots
                .iter()
                .filter(|snapshot| app.subagent_widget_mode().shows(snapshot.background))
                .collect::<Vec<_>>();
            let height = widget_height(&snapshots, terminal.height)?;
            Some(
                visible_snapshots(&snapshots, height)
                    .into_iter()
                    .map(|snapshot| snapshot.id.clone())
                    .collect(),
            )
        })
        .unwrap_or_default();
    (
        result.snapshots,
        WidgetVisibility {
            visible_ids,
            animation_active: result.presence.animating,
        },
    )
}

fn widget_scope(mode: AgentWidgetMode) -> Option<crate::subagents::runs::SubagentRunScope> {
    use crate::subagents::runs::SubagentRunScope;

    match mode {
        AgentWidgetMode::Background => Some(SubagentRunScope::Background),
        AgentWidgetMode::All => Some(SubagentRunScope::All),
        AgentWidgetMode::Off => None,
    }
}

pub(crate) fn widget_surface_available(app: &App, terminal: Rect) -> bool {
    terminal.height >= MIN_TERMINAL_HEIGHT
        && terminal.width > 2
        && app.subagent_widget_mode() != AgentWidgetMode::Off
        && !app.state.mentions.is_active()
        && !app.state.view.overlay.is_open()
}

fn terminal_summary_line(
    snapshot: &SubagentSnapshot,
    connector: &str,
    width: usize,
) -> Line<'static> {
    let symbol = match snapshot.status {
        SubagentStatus::Completed => '✓',
        SubagentStatus::Failed => '✗',
        SubagentStatus::Deadline => '◷',
        SubagentStatus::Stopped => '■',
        SubagentStatus::Queued | SubagentStatus::Running => '•',
    };
    let prefix = format!("{connector} {symbol} ");
    let suffix = format!(" · {}", snapshot.status.label());
    let prefix_width = usize::from(prefix.as_str().cell_width());
    let suffix_width = usize::from(suffix.as_str().cell_width());
    let label_width = width
        .saturating_sub(prefix_width)
        .saturating_sub(suffix_width);
    let mut spans = vec![Span::styled(prefix, Style::default().fg(accent_color()))];
    spans.extend(agent_label_spans(snapshot, label_width));
    if suffix_width <= width.saturating_sub(prefix_width) {
        spans.push(Span::styled(suffix, Style::default().fg(muted_color())));
    }
    Line::from(spans)
}

fn run_summary_line(snapshot: &SubagentSnapshot, connector: &str, width: usize) -> Line<'static> {
    let prefix = format!("{connector} {} ", spinner(snapshot.elapsed));
    let prefix_width = usize::from(prefix.as_str().cell_width());
    if prefix_width >= width {
        return Line::from(Span::styled(
            truncate_to_width(&prefix, width),
            Style::default().fg(accent_color()),
        ));
    }

    let separator = " · ";
    let separator_width = usize::from(separator.cell_width());
    let metrics = metrics_for_width(snapshot, width, prefix_width, separator_width);
    let metrics_width = metrics
        .as_ref()
        .map_or(0, |value| usize::from(value.as_str().cell_width()));
    let label_width = width
        .saturating_sub(prefix_width)
        .saturating_sub(metrics_width)
        .saturating_sub(if metrics.is_some() {
            separator_width
        } else {
            0
        });

    let mut spans = vec![Span::styled(prefix, Style::default().fg(accent_color()))];
    spans.extend(agent_label_spans(snapshot, label_width));
    if let Some(metrics) = metrics {
        spans.push(Span::styled(separator, Style::default().fg(muted_color())));
        spans.push(Span::styled(metrics, Style::default().fg(muted_color())));
    }
    Line::from(spans)
}

fn metrics_for_width(
    snapshot: &SubagentSnapshot,
    total_width: usize,
    prefix_width: usize,
    separator_width: usize,
) -> Option<String> {
    let label_width = if total_width >= 64 {
        COMFORTABLE_AGENT_LABEL_WIDTH
    } else {
        MIN_AGENT_LABEL_WIDTH
    };
    let candidates = metric_candidates(snapshot);
    if let Some(candidate) = candidates.into_iter().find(|candidate| {
        prefix_width
            .saturating_add(label_width)
            .saturating_add(separator_width)
            .saturating_add(usize::from(candidate.as_str().cell_width()))
            <= total_width
    }) {
        return Some(candidate);
    }

    let available = total_width
        .saturating_sub(prefix_width)
        .saturating_sub(label_width)
        .saturating_sub(separator_width);
    if available < MIN_TRUNCATED_METRICS_WIDTH {
        return None;
    }
    Some(truncate_to_width_with_ellipsis(
        &minimal_metrics(snapshot),
        available,
    ))
}

fn metric_candidates(snapshot: &SubagentSnapshot) -> [String; 3] {
    presentation_metric_candidates(&snapshot.presentation())
}

fn minimal_metrics(snapshot: &SubagentSnapshot) -> String {
    presentation_metric_candidates(&snapshot.presentation())[2].clone()
}

pub(crate) fn presentation_metric_candidates(run: &SubagentRunPresentation) -> [String; 3] {
    let remaining = remaining_label(run);
    let compactions = if run.compactions == 0 {
        String::new()
    } else {
        format!(" · ⇊{}", run.compactions)
    };
    let context = run.context_percent.unwrap_or_default();
    let full = format!(
        "attempt {} · {remaining} · {} tools · {} token ({context}%{compactions})",
        run.attempt,
        run.tool_uses,
        compact_count(run.tokens)
    );
    let compact = format!(
        "#{} · {remaining} · {} tools · {} · {context}%{compactions}",
        run.attempt,
        run.tool_uses,
        compact_count(run.tokens)
    );
    let minimal = format!(
        "#{} · {remaining} · {}",
        run.attempt,
        compact_count(run.tokens)
    );
    [full, compact, minimal]
}

pub(crate) fn presentation_work_metrics(run: &SubagentRunPresentation) -> String {
    format!(
        "{} turns · {} tools · {} token{}",
        run.turns,
        run.tool_uses,
        compact_count(run.tokens),
        if run.tokens == 1 { "" } else { "s" }
    )
}

pub(crate) fn time_progress_label(run: &SubagentRunPresentation) -> String {
    let remaining = remaining_label(run);
    if run.phase.is_empty() {
        remaining
    } else {
        format!("{} · {remaining}", run.phase)
    }
}

fn remaining_label(run: &SubagentRunPresentation) -> String {
    let remaining = duration(std::time::Duration::from_millis(run.remaining_ms));
    format!("{remaining} left")
}

fn agent_label_spans(snapshot: &SubagentSnapshot, width: usize) -> Vec<Span<'static>> {
    if width == 0 {
        return Vec::new();
    }
    let name = display_agent_name(&snapshot.agent);
    let name_width = usize::from(name.as_str().cell_width());
    if name_width >= width {
        return vec![Span::styled(
            truncate_to_width_with_ellipsis(&name, width),
            Style::default().add_modifier(Modifier::BOLD),
        )];
    }

    let mut spans = vec![Span::styled(
        name,
        Style::default().add_modifier(Modifier::BOLD),
    )];
    let description = single_line(&snapshot.description);
    let description_width = width.saturating_sub(name_width).saturating_sub(2);
    if !description.is_empty() && description_width >= MIN_DESCRIPTION_WIDTH {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(
            truncate_to_width_with_ellipsis(&description, description_width),
            Style::default().fg(text_color()),
        ));
    }
    spans
}

fn activity_line(
    snapshot: &SubagentSnapshot,
    has_following_item: bool,
    width: usize,
) -> Line<'static> {
    let connector = if has_following_item {
        "│    ⎿  "
    } else {
        "     ⎿  "
    };
    let activity = single_line(&snapshot.activity);
    let activity = if activity.is_empty() {
        "working".to_string()
    } else {
        activity.trim_end_matches(['.', '…']).to_string()
    };
    let connector_width = usize::from(connector.cell_width());
    if connector_width >= width {
        return Line::from(Span::styled(
            truncate_to_width(connector, width),
            Style::default().fg(accent_color()),
        ));
    }
    Line::from(vec![
        Span::styled(connector, Style::default().fg(accent_color())),
        Span::styled(
            truncate_to_width_with_ellipsis(
                &format!("{activity}…"),
                width.saturating_sub(connector_width),
            ),
            Style::default().fg(muted_color()),
        ),
    ])
}

fn tail_summary(hidden_running: usize, hidden_terminal: usize, queued: usize) -> String {
    let mut parts = Vec::new();
    if hidden_running > 0 {
        parts.push(format!("{hidden_running} more running"));
    }
    if hidden_terminal > 0 {
        parts.push(format!("{hidden_terminal} recent outcome"));
    }
    if queued > 0 {
        parts.push(format!("{queued} queued"));
    }
    parts.join(" · ")
}

pub(crate) fn inline_progress(snapshot: &SubagentSnapshot, shown_in_widget: bool) -> String {
    let activity = single_line(&snapshot.activity);
    let activity = if activity.is_empty() {
        "working".to_string()
    } else {
        activity.trim_end_matches(['.', '…']).to_string()
    };
    if shown_in_widget {
        format!("{activity}…")
    } else {
        let metrics = presentation_work_metrics(&snapshot.presentation());
        format!("{metrics}\n⎿ {activity}…")
    }
}

pub(crate) fn inline_progress_with_terminal_output(
    snapshot: &SubagentSnapshot,
    shown_in_widget: bool,
    terminal_output: Option<&str>,
) -> String {
    terminal_output
        .filter(|output| !output.trim().is_empty())
        .map_or_else(
            || inline_progress(snapshot, shown_in_widget),
            ToOwned::to_owned,
        )
}

fn single_line(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn display_agent_name(name: &str) -> String {
    let normalized = single_line(name);
    let mut characters = normalized.chars();
    characters.next().map_or_else(
        || "Agent".to_string(),
        |first| first.to_uppercase().chain(characters).collect(),
    )
}

fn compact_count(value: u64) -> String {
    if value >= 1_000_000 {
        compact_decimal(value, 1_000_000, "m")
    } else if value >= 1_000 {
        compact_decimal(value, 1_000, "k")
    } else {
        value.to_string()
    }
}

fn compact_decimal(value: u64, unit: u64, suffix: &str) -> String {
    let tenths = ((u128::from(value) * 10) + (u128::from(unit) / 2)) / u128::from(unit);
    format!(
        "{}.{tenths_digit}{suffix}",
        tenths / 10,
        tenths_digit = tenths % 10
    )
}

fn duration(value: std::time::Duration) -> String {
    let seconds = value.as_secs();
    if seconds >= 60 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{:.1}s", value.as_secs_f64())
    }
}

pub(crate) fn spinner_frame(elapsed: std::time::Duration) -> char {
    const FRAMES: [char; 8] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧'];
    let frame_count = u128::try_from(FRAMES.len()).expect("spinner frame count should fit u128");
    let interval = crate::app::VISUAL_FRAME_INTERVAL.as_nanos();
    let frame = usize::try_from((elapsed.as_nanos() / interval) % frame_count)
        .expect("spinner frame index should fit usize");
    FRAMES[frame]
}

fn spinner(elapsed: std::time::Duration) -> char {
    spinner_frame(elapsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        app::events::EventHandler,
        commands::CommandPalette,
        config::{ConfigStore, SubagentSettings},
        session::SessionConfig,
        state::{Overlay, ReferenceToken},
        subagents::runs::{SubagentSnapshot, SubagentStatus},
    };

    fn app_with_mode(widget_mode: AgentWidgetMode) -> App {
        let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
        let mut session_config = SessionConfig::with_id(cwd, cersei_memory::new_session_id());
        session_config.subagents = SubagentSettings {
            widget_mode,
            ..SubagentSettings::default()
        };
        App::new_with_config_store(
            EventHandler::new_for_test(),
            session_config,
            ConfigStore::for_test(),
            Vec::new(),
        )
    }

    fn snapshot(
        id: &str,
        status: SubagentStatus,
        background: bool,
        description: &str,
    ) -> SubagentSnapshot {
        SubagentSnapshot {
            id: id.to_string(),
            agent: "explore".to_string(),
            description: description.to_string(),

            attempt: 1,
            status,
            background,
            parent_tool_call_id: Some(format!("tool-{id}")),
            turns: 3,
            timeout: std::time::Duration::from_mins(30),
            remaining: std::time::Duration::from_mins(15),
            phase: "implement".to_string(),
            tool_uses: 5,
            tokens: 12_400,
            context_percent: 8.0,
            compactions: 0,
            elapsed: std::time::Duration::from_millis(4_200),
            activity: "searching".to_string(),
        }
    }

    #[test]
    fn tick_snapshots_keeps_recent_terminal_runs_for_inline_projection() {
        let app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot(
                "background",
                SubagentStatus::Running,
                true,
                "Background work",
            ),
        );
        insert(
            &app,
            snapshot(
                "foreground",
                SubagentStatus::Running,
                false,
                "Foreground work",
            ),
        );
        insert(
            &app,
            snapshot(
                "completed",
                SubagentStatus::Completed,
                true,
                "Finished work",
            ),
        );

        let (snapshots, _) = tick_snapshots(&app, None);
        let ids = snapshots
            .iter()
            .map(|snapshot| snapshot.id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(ids, ["background", "foreground", "completed"]);
    }

    #[test]
    fn tick_visibility_tracks_only_runs_rendered_by_the_widget() {
        let app = app_with_mode(AgentWidgetMode::Background);
        for index in 0..5 {
            insert(
                &app,
                snapshot(
                    &format!("running-{index}"),
                    SubagentStatus::Running,
                    true,
                    "Overflow work",
                ),
            );
        }
        insert(
            &app,
            snapshot("queued", SubagentStatus::Queued, true, "Queued work"),
        );

        let (snapshots, visibility) = tick_snapshots(&app, Some(Rect::new(0, 0, 80, 24)));

        assert!(visibility.shows("running-0"));
        assert!(visibility.shows("running-1"));
        assert!(visibility.shows("running-2"));
        assert!(!visibility.shows("running-3"));
        assert!(!visibility.shows("running-4"));
        assert!(!visibility.shows("queued"));
        for snapshot in snapshots {
            let progress = inline_progress(&snapshot, visibility.shows(&snapshot.id));
            if visibility.shows(&snapshot.id) {
                assert!(!progress.contains('\n'));
            } else {
                assert!(progress.contains("3 turns · 5 tools · 12.4k tokens"));
                assert!(progress.contains("\n⎿ "));
            }
        }
    }

    fn insert(app: &App, snapshot: SubagentSnapshot) {
        app.subagents.insert_snapshot_for_test(snapshot);
    }

    fn prepared_height(app: &App, terminal_height: u16) -> u16 {
        prepare(app, Rect::new(0, 0, 80, terminal_height)).map_or(0, |widget| widget.height())
    }

    fn rendered_rows_at_terminal(
        app: &App,
        width: u16,
        height: u16,
        terminal_height: u16,
    ) -> Vec<String> {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        if let Some(widget) = prepare(app, Rect::new(0, 0, width, terminal_height)) {
            widget.render(Some(area), &mut buffer);
        }
        (area.top()..area.bottom())
            .map(|row| {
                (area.left()..area.right())
                    .map(|column| buffer[(column, row)].symbol())
                    .collect::<String>()
            })
            .collect()
    }

    fn rendered_rows(app: &App, width: u16, height: u16) -> Vec<String> {
        rendered_rows_at_terminal(app, width, height, 24)
    }

    fn rendered_text(app: &App, width: u16, height: u16) -> String {
        rendered_rows(app, width, height)
            .into_iter()
            .map(|row| row.trim_end().to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn widget_semantic_role_and_responsive_width_matrix() {
        fn render_buffer(app: &App, width: u16, height: u16) -> Buffer {
            let area = Rect::new(0, 0, width, height);
            let mut buffer = Buffer::empty(area);
            prepare(app, Rect::new(0, 0, width, 24))
                .expect("widget should render")
                .render(Some(area), &mut buffer);
            buffer
        }

        let app = app_with_mode(AgentWidgetMode::Background);
        let mut run = snapshot(
            "agent-test",
            SubagentStatus::Running,
            true,
            "Find auth files",
        );
        run.compactions = 2;
        insert(&app, run);
        assert_eq!(prepared_height(&app, 24), 3, "wide fixture height");
        let width_cases = [
            (
                "full metrics at 120 columns",
                120,
                vec![
                    "● Agents",
                    "└─ ⠸ Explore  Find auth files · attempt 1 · 15m00s left · 5 tools · 12.4k token (8% · ⇊2)",
                    "     ⎿  searching…",
                ],
            ),
            (
                "priority clipping at 80 columns",
                80,
                vec![
                    "● Agents",
                    "└─ ⠸ Explore  Find auth files · #1 · 15m00s left · 12.4k",
                    "     ⎿  searching…",
                ],
            ),
        ];
        for (case, width, expected) in width_cases {
            let actual = rendered_rows(&app, width, 3)
                .into_iter()
                .map(|row| row.trim_end().to_string())
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{case}: exact rows");
        }

        let overflow = app_with_mode(AgentWidgetMode::Background);
        for index in 0..5 {
            insert(
                &overflow,
                snapshot(
                    &format!("running-{index}"),
                    SubagentStatus::Running,
                    true,
                    "Overflow agent",
                ),
            );
        }
        insert(
            &overflow,
            snapshot("queued", SubagentStatus::Queued, true, "Queued agent"),
        );
        let buffers = [
            render_buffer(&app, 100, 3),
            render_buffer(&overflow, 100, MAX_WIDGET_HEIGHT),
        ];
        let mut seen = std::collections::HashSet::new();
        for buffer in &buffers {
            for cell in buffer.content() {
                if ["├", "└", "─", "│", "⎿"].contains(&cell.symbol()) {
                    assert_eq!(
                        cell.fg,
                        accent_color(),
                        "connector {} semantic role",
                        cell.symbol()
                    );
                    seen.insert(cell.symbol().to_string());
                }
            }
        }
        assert_eq!(
            seen,
            ["├", "└", "─", "│", "⎿"]
                .into_iter()
                .map(ToString::to_string)
                .collect(),
            "all connector glyph cases"
        );
    }

    #[test]
    fn background_mode_omits_foreground_run_to_avoid_inline_duplication() {
        let app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot(
                "background",
                SubagentStatus::Running,
                true,
                "Background work",
            ),
        );
        insert(
            &app,
            snapshot(
                "foreground",
                SubagentStatus::Running,
                false,
                "Foreground inline work",
            ),
        );

        assert_eq!(prepared_height(&app, 24), 3);
        let rendered = rendered_text(&app, 100, 3);
        assert!(rendered.contains("Background work"));
        assert!(!rendered.contains("Foreground inline work"));
    }

    #[test]
    fn all_mode_keeps_foreground_and_background_runs_in_launch_order() {
        let app = app_with_mode(AgentWidgetMode::All);
        insert(
            &app,
            snapshot(
                "b-background",
                SubagentStatus::Running,
                true,
                "First launched",
            ),
        );
        insert(
            &app,
            snapshot(
                "a-foreground",
                SubagentStatus::Running,
                false,
                "Second launched",
            ),
        );

        assert_eq!(prepared_height(&app, 24), 5);
        let rendered = rendered_text(&app, 100, 5);
        let first = rendered.find("First launched").expect("background row");
        let second = rendered.find("Second launched").expect("foreground row");
        assert!(first < second);
    }
    #[test]
    fn running_and_immediate_failure_render_in_launch_order_before_expiry() {
        let app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot(
                "running-first",
                SubagentStatus::Running,
                true,
                "Still running",
            ),
        );
        let mut failed = snapshot(
            "failed-second",
            SubagentStatus::Failed,
            true,
            "Failed immediately",
        );
        failed.activity = "failed".to_string();
        insert(&app, failed);

        assert_eq!(prepared_height(&app, 24), 4);
        let rendered = rendered_text(&app, 100, 4);
        let running = rendered.find("Still running").expect("running row");
        let failed = rendered
            .find("Failed immediately")
            .expect("failed terminal row");
        assert!(running < failed);
        assert!(rendered.contains("✗"));
        assert!(rendered.contains("failed"));

        let after_expiry = visible_widget_snapshots(&app, std::time::Duration::ZERO);
        assert_eq!(after_expiry.len(), 1);
        assert_eq!(after_expiry[0].id, "running-first");
    }

    #[test]
    fn off_mode_never_renders_even_when_given_a_stale_area() {
        let app = app_with_mode(AgentWidgetMode::Off);
        insert(
            &app,
            snapshot(
                "background",
                SubagentStatus::Running,
                true,
                "Must stay hidden",
            ),
        );

        assert_eq!(prepared_height(&app, 24), 0);
        assert!(rendered_text(&app, 80, 3).trim().is_empty());
    }

    #[test]
    fn queued_runs_collapse_into_one_summary_row() {
        let app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot("running", SubagentStatus::Running, true, "Current work"),
        );
        for index in 0..3 {
            insert(
                &app,
                snapshot(
                    &format!("queued-{index}"),
                    SubagentStatus::Queued,
                    true,
                    "Queued work",
                ),
            );
        }

        assert_eq!(prepared_height(&app, 24), 4);
        let rendered = rendered_text(&app, 100, 4);
        assert_eq!(rendered.matches("Queued work").count(), 0);
        assert!(rendered.ends_with("└─ 3 queued"));
    }

    #[test]
    fn overflow_reports_hidden_running_and_queued_counts() {
        let app = app_with_mode(AgentWidgetMode::Background);
        for index in 0..5 {
            insert(
                &app,
                snapshot(
                    &format!("running-{index}"),
                    SubagentStatus::Running,
                    true,
                    &format!("Visible candidate {index}"),
                ),
            );
        }
        for index in 0..2 {
            insert(
                &app,
                snapshot(
                    &format!("queued-{index}"),
                    SubagentStatus::Queued,
                    true,
                    "Queued work",
                ),
            );
        }

        assert_eq!(prepared_height(&app, 24), MAX_WIDGET_HEIGHT);
        let rendered = rendered_text(&app, 100, MAX_WIDGET_HEIGHT);
        assert_eq!(rendered.matches("Visible candidate").count(), 3);
        assert!(rendered.ends_with("└─ 2 more running · 2 queued"));
    }

    #[test]
    fn narrow_widget_truncates_description_before_core_metrics() {
        let app = app_with_mode(AgentWidgetMode::Background);
        let mut run = snapshot(
            "long-running",
            SubagentStatus::Running,
            true,
            "A very long description that must not displace progress",
        );
        run.agent = "agent".to_string();
        run.turns = 32;
        run.tool_uses = 38;
        run.tokens = 91_000;
        run.context_percent = 84.0;
        run.compactions = 2;
        run.elapsed = std::time::Duration::from_secs(137);
        run.activity = "editing\n2 files".to_string();
        insert(&app, run);

        let rows = rendered_rows(&app, 54, 3);
        assert_eq!(rows.len(), 3);
        assert!(!rows[1].contains("implement"));
        assert!(rows[1].contains("15m00s"));
        assert!(rows[1].contains("91.0k"));
        assert!(!rows[1].contains("2m17s"));
        assert!(!rows[1].contains("must not displace"));
        assert!(rows[2].contains("editing 2 files…"));
        assert!(
            rows.iter()
                .all(|row| usize::from(row.as_str().cell_width()) == 54)
        );
    }

    #[test]
    fn very_narrow_widget_omits_ellipsis_only_description() {
        let app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot(
                "narrow-description",
                SubagentStatus::Running,
                true,
                "Verify active widget",
            ),
        );

        let rows = rendered_rows(&app, 34, 3);

        assert!(!rows[1].contains("Explore  ."));
        assert!(!rows[1].contains('↻'));
        assert!(rows[2].contains("searching"));
    }

    #[test]
    fn short_terminal_caps_widget_and_summarizes_overflow() {
        let app = app_with_mode(AgentWidgetMode::Background);
        for index in 0..5 {
            insert(
                &app,
                snapshot(
                    &format!("running-{index}"),
                    SubagentStatus::Running,
                    true,
                    &format!("Run {index}"),
                ),
            );
        }

        assert_eq!(prepared_height(&app, MIN_TERMINAL_HEIGHT - 1), 0);
        assert_eq!(prepared_height(&app, MIN_TERMINAL_HEIGHT), 3);
        let rendered = rendered_rows_at_terminal(&app, 80, 3, MIN_TERMINAL_HEIGHT)
            .into_iter()
            .map(|row| row.trim_end().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(rendered.matches("Run ").count(), 0);
        assert!(rendered.contains("└─ 5 more running"));
    }

    #[test]
    fn composer_overlays_hide_widget_without_collision() {
        let mut app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot(
                "background",
                SubagentStatus::Running,
                true,
                "Hidden under overlay",
            ),
        );

        app.state.view.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));
        assert_eq!(prepared_height(&app, 24), 0);
        assert!(rendered_text(&app, 80, 3).trim().is_empty());

        app.state.view.overlay = Overlay::None;
        app.state
            .mentions
            .open_or_update(ReferenceToken::new(0, 1, String::new()));
        assert_eq!(prepared_height(&app, 24), 0);
        assert!(rendered_text(&app, 80, 3).trim().is_empty());
    }

    #[test]
    fn prepared_layout_reserves_widget_between_transcript_and_composer() {
        let mut app = app_with_mode(AgentWidgetMode::Background);
        insert(
            &app,
            snapshot("background", SubagentStatus::Running, true, "Layout check"),
        );
        let area = Rect::new(0, 0, 100, 24);
        let mut transcript_cache = crate::ui::transcript::TranscriptRenderCache::default();
        let mut prompt_cache = crate::ui::prompt::PromptRenderCache::default();

        let prepared =
            crate::ui::prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        let agents = prepared.areas.agents.expect("agent widget area");

        assert_eq!(agents.top(), prepared.areas.messages.bottom() + 1);
        assert!(agents.bottom() <= prepared.areas.input.top());
        assert_eq!(agents.height, 3);
    }
}
