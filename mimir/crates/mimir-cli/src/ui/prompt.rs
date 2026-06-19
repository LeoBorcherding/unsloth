use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::state::{
    InputMode, Overlay, PendingPermissionRequest, PermissionApprovalAction, PlanAction,
    PlanActionChooser, PromptEditor, TranscriptExpansion,
};

use super::{
    layout::{PROMPT_HEIGHT, pad_to_width, prompt_layout_with_gutter},
    theme::{
        ACCENT, APP_BG, PROMPT_BG, SUBTLE_TEXT, TEXT, bash_prompt_marker_style, cursor_style,
        input_border_style, prompt_marker_style, prompt_style,
    },
};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";
const PLAN_PLACEHOLDER: &str = "What are we planning?";
const BASH_PLACEHOLDER: &str = "Type your command...";
const PROMPT_BORDER_SYMBOL: &str = "▌";
const PROMPT_BORDER_WIDTH: u16 = 1;
const PROMPT_LEFT_PADDING: u16 = 1;
const CHOOSER_DESCRIPTION_GAP: usize = 4;
const CHOOSER_OPTION_LABEL_COLUMN: u16 = 5;

struct ChooserOption {
    label: &'static str,
    description: String,
    selected: bool,
}

pub(super) fn prompt_area_height(app: &App) -> u16 {
    if permission_action_chooser_is_visible(app) {
        chooser_height(PermissionApprovalAction::actions().len())
    } else if plan_action_chooser_is_visible(app) {
        chooser_height(PlanActionChooser::actions().len())
    } else {
        PROMPT_HEIGHT
    }
}

pub(super) fn prompt_area_uses_full_width(app: &App) -> bool {
    permission_action_chooser_is_visible(app) || plan_action_chooser_is_visible(app)
}

pub(super) fn prompt_area_has_plan_action_chooser(app: &App) -> bool {
    plan_action_chooser_is_visible(app)
}

fn chooser_height(action_count: usize) -> u16 {
    u16::try_from(action_count)
        .unwrap_or(u16::MAX)
        .saturating_add(4)
}

pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    if app.state.transcript.transcript_expansion_is_open() {
        buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));
        render_transcript_controls(app.state.transcript.transcript_expansion(), area, buf);
        return;
    }

    if let Some(request) = app.state.permissions.current()
        && !app.state.view.overlay.is_open()
    {
        render_permission_action_chooser(
            request,
            app.state.permissions.selected_action(),
            area,
            buf,
        );
        return;
    }

    if let Some(action) = app.state.plan.review_action()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
    {
        render_plan_action_chooser(app, action, area, buf);
        return;
    }

    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.line_count(),
        _ => app.state.prompt.line_count(),
    };
    render_prompt_border(area, buf);
    let input_mode = app.state.input_mode();
    let marker = prompt_marker(input_mode);
    let gutter_width = PROMPT_BORDER_WIDTH
        .saturating_add(PROMPT_LEFT_PADDING)
        .saturating_add(marker_width(marker));
    let (marker_y, editor_area) = prompt_layout_with_gutter(area, line_count, gutter_width);
    render_prompt_marker(
        area,
        marker_y,
        marker,
        prompt_marker_style_for(input_mode),
        buf,
    );

    if app.state.view.is_streaming {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style)).render(editor_area, buf);
        return;
    }

    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_prompt_editor(
            &commands.filter,
            editor_area,
            app.state.view.cursor_visible,
            buf,
        );
        return;
    }

    let cursor_visible = app.state.view.cursor_visible && !app.state.view.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(
            editor_area,
            cursor_visible,
            prompt_placeholder(input_mode),
            buf,
        );
        return;
    }

    render_prompt_editor(&app.state.prompt, editor_area, cursor_visible, buf);
}

fn render_permission_action_chooser(
    request: &PendingPermissionRequest,
    selected: PermissionApprovalAction,
    area: Rect,
    buf: &mut Buffer,
) {
    let actions = PermissionApprovalAction::actions();
    let options = actions
        .iter()
        .map(|action| ChooserOption {
            label: action.label(),
            description: permission_action_description(*action).to_string(),
            selected: *action == selected,
        })
        .collect::<Vec<_>>();
    render_numbered_chooser(request.title(), &options, area, buf);
}

fn permission_action_description(action: PermissionApprovalAction) -> &'static str {
    match action {
        PermissionApprovalAction::AllowOnce => "Approve this request.",
        PermissionApprovalAction::AllowForSession => "Approve matching requests this session.",
        PermissionApprovalAction::Deny => "Block this request.",
    }
}

fn render_plan_action_chooser(app: &App, action: &PlanActionChooser, area: Rect, buf: &mut Buffer) {
    let options = PlanActionChooser::actions()
        .iter()
        .enumerate()
        .map(|(index, option)| ChooserOption {
            label: option.label(),
            description: plan_action_description(*option, app),
            selected: index == action.selected_index(),
        })
        .collect::<Vec<_>>();
    render_numbered_chooser("Implement this plan?".to_string(), &options, area, buf);
}

fn plan_action_description(action: PlanAction, app: &App) -> String {
    match action {
        PlanAction::Implement => "Switch to Default and start coding.".to_string(),
        PlanAction::ClearContextAndImplement => clear_context_description(app),
        PlanAction::StayInPlan => "Continue planning with the model.".to_string(),
    }
}

fn clear_context_description(app: &App) -> String {
    let window = app.state.stats.context_window;
    if window == 0 {
        return "Fresh thread.".to_string();
    }

    let used = app.state.stats.context_token_estimate;
    let percent = ((u128::from(used) * 100) / u128::from(window)).min(100);
    format!("Fresh thread. Context: {percent}% used.")
}

fn render_numbered_chooser(title: String, options: &[ChooserOption], area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }

    render_chooser_title(title, area, 1, buf);

    let label_width = options
        .iter()
        .enumerate()
        .map(|(index, option)| numbered_label(index, option.label).chars().count())
        .max()
        .unwrap_or_default();

    for (index, option) in options.iter().enumerate() {
        let row = u16::try_from(index).unwrap_or(u16::MAX).saturating_add(3);
        if row >= area.height {
            break;
        }
        let y = area.y.saturating_add(row);
        Paragraph::new(chooser_option_line(index, option, label_width, area.width))
            .render(Rect::new(area.x, y, area.width, 1), buf);
    }
}

fn render_chooser_title(title: String, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }

    let x_offset = CHOOSER_OPTION_LABEL_COLUMN.min(area.width);
    let width = area.width.saturating_sub(x_offset);
    Paragraph::new(Span::styled(
        pad_to_width(title, width),
        prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD),
    ))
    .render(
        Rect::new(
            area.x.saturating_add(x_offset),
            area.y.saturating_add(row),
            width,
            1,
        ),
        buf,
    );
}

fn chooser_option_line(
    index: usize,
    option: &ChooserOption,
    label_width: usize,
    width: u16,
) -> Line<'static> {
    let selected_style = prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD);
    let selected_description_style = prompt_style().fg(ACCENT);
    let label_style = if option.selected {
        selected_style
    } else {
        prompt_style().fg(TEXT)
    };
    let description_style = if option.selected {
        selected_description_style
    } else {
        prompt_style().fg(SUBTLE_TEXT)
    };
    let prefix = if option.selected { "→ " } else { "  " };
    let label = numbered_label(index, option.label);
    let prefix_width = prefix.chars().count();
    let label_text_width = label.chars().count();
    let description_column = prefix_width
        .saturating_add(label_width)
        .saturating_add(CHOOSER_DESCRIPTION_GAP);
    let mut spans = vec![
        Span::styled(prefix.to_string(), selected_marker_style(option.selected)),
        Span::styled(label, label_style),
    ];

    let width = usize::from(width);
    if width > description_column && !option.description.is_empty() {
        let padding = description_column.saturating_sub(prefix_width + label_text_width);
        spans.push(Span::styled(" ".repeat(padding), prompt_style()));
        let remaining_width = width.saturating_sub(description_column);
        let description = truncate_chars(&option.description, remaining_width);
        if !description.is_empty() {
            spans.push(Span::styled(description, description_style));
        }
    }

    Line::from(spans)
}

fn selected_marker_style(selected: bool) -> Style {
    if selected {
        prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD)
    } else {
        prompt_style().fg(TEXT)
    }
}

fn numbered_label(index: usize, label: &str) -> String {
    format!("{}. {label}", index.saturating_add(1))
}

fn truncate_chars(value: &str, width: usize) -> String {
    value.chars().take(width).collect()
}

fn permission_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_some()
        && !app.state.view.overlay.is_open()
}

fn plan_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_none()
        && app.state.plan.review_action().is_some()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
}

fn render_prompt_border(area: Rect, buf: &mut Buffer) {
    if area.width == 0 {
        return;
    }

    let style = input_border_style().bg(PROMPT_BG);
    for y in area.y..area.bottom() {
        buf[(area.x, y)].set_symbol(PROMPT_BORDER_SYMBOL);
        buf[(area.x, y)].set_style(style);
    }
}

fn render_prompt_marker(
    area: Rect,
    marker_y: u16,
    marker: &'static str,
    style: Style,
    buf: &mut Buffer,
) {
    let x = area
        .x
        .saturating_add(PROMPT_BORDER_WIDTH)
        .saturating_add(PROMPT_LEFT_PADDING);
    Paragraph::new(Span::styled(marker, style)).render(
        Rect::new(
            x,
            marker_y,
            area.width
                .saturating_sub(PROMPT_BORDER_WIDTH.saturating_add(PROMPT_LEFT_PADDING))
                .min(marker_width(marker)),
            1,
        ),
        buf,
    );
}

fn prompt_marker_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Bash => bash_prompt_marker_style(),
        InputMode::Chat | InputMode::Plan => prompt_marker_style(),
    }
}

fn render_prompt_editor(editor: &PromptEditor, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let mut prompt = editor.textarea().clone();
    prompt.set_style(prompt_style().fg(TEXT));
    if !cursor_visible {
        prompt.set_cursor_style(Style::default());
    }
    (&prompt).render(area, buf);
}

fn render_empty_prompt(
    area: Rect,
    cursor_visible: bool,
    placeholder: &'static str,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    Paragraph::new(Span::styled(placeholder, prompt_style().fg(SUBTLE_TEXT))).render(
        Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(1),
            1,
        ),
        buf,
    );
}

const fn prompt_marker(mode: InputMode) -> &'static str {
    match mode {
        InputMode::Chat => "> ",
        InputMode::Plan => "Plan >   ",
        InputMode::Bash => "Bash !   ",
    }
}

const fn prompt_placeholder(mode: InputMode) -> &'static str {
    match mode {
        InputMode::Chat => PROMPT_PLACEHOLDER,
        InputMode::Plan => PLAN_PLACEHOLDER,
        InputMode::Bash => BASH_PLACEHOLDER,
    }
}

fn marker_width(marker: &str) -> u16 {
    u16::try_from(marker.chars().count()).unwrap_or(u16::MAX)
}

fn render_transcript_controls(mode: TranscriptExpansion, area: Rect, buf: &mut Buffer) {
    let rule = "─".repeat(usize::from(area.width));
    let control_style = Style::default().fg(SUBTLE_TEXT).bg(APP_BG);
    Paragraph::new(Line::from(Span::styled(rule, control_style)))
        .render(Rect::new(area.x, area.y, area.width, 1), buf);

    render_centered_control("Esc to exit", area, 1, buf);
    let show_more = match mode {
        TranscriptExpansion::LatestAssistant => "Ctrl+N to show more",
        TranscriptExpansion::FullSession | TranscriptExpansion::None => "full transcript",
    };
    render_centered_control(show_more, area, 2, buf);
}

fn render_centered_control(text: &str, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }
    let text_width = u16::try_from(text.len()).unwrap_or(u16::MAX);
    let x = area
        .x
        .saturating_add(area.width.saturating_sub(text_width) / 2);
    Paragraph::new(Span::styled(
        text.to_string(),
        Style::default().fg(SUBTLE_TEXT).bg(APP_BG),
    ))
    .render(
        Rect::new(
            x,
            area.y.saturating_add(row),
            area.width.saturating_sub(x - area.x),
            1,
        ),
        buf,
    );
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use crate::{app::App, commands::CommandPalette, state::Overlay};

    use super::*;

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    fn row_is_blank(buffer: &Buffer, area: Rect, row: u16) -> bool {
        (area.x..area.right()).all(|column| buffer[(column, row)].symbol() == " ")
    }

    fn prompt_background_fills(buffer: &Buffer) -> bool {
        buffer
            .content
            .iter()
            .all(|cell| cell.bg == super::super::theme::PROMPT_BG)
    }

    fn char_index(value: &str, needle: &str) -> Option<usize> {
        value
            .find(needle)
            .map(|byte_index| value[..byte_index].chars().count())
    }

    #[tokio::test]
    async fn prompt_area_uses_prompt_background() {
        let app = App::new();
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(buffer.content.iter().all(|cell| {
            cell.bg == super::super::theme::PROMPT_BG || cell.bg == super::super::theme::ACCENT
        }));
    }

    #[tokio::test]
    async fn prompt_marker_has_left_padding() {
        let app = App::new();
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert_eq!(buffer[(0, 1)].symbol(), PROMPT_BORDER_SYMBOL);
        assert_eq!(buffer[(0, 1)].fg, super::super::theme::MUTED_TEXT);
        assert_eq!(buffer[(0, 1)].bg, super::super::theme::PROMPT_BG);
        assert_eq!(buffer[(1, 1)].symbol(), " ");
        assert_eq!(buffer[(2, 1)].symbol(), ">");
        assert_eq!(buffer[(4, 1)].bg, super::super::theme::ACCENT);
    }

    #[tokio::test]
    async fn bash_prompt_marker_uses_orange() {
        let mut app = App::new();
        app.state.set_input_mode(InputMode::Bash);
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert_eq!(buffer[(2, 1)].symbol(), "B");
        assert_eq!(buffer[(2, 1)].fg, super::super::theme::ORANGE);
    }

    #[tokio::test]
    async fn inline_command_menu_filter_renders_in_prompt_area() {
        let mut app = App::new();
        app.state.insert_str("draft");
        app.state.view.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains('/'));
        assert!(!text.contains("draft"));
    }

    #[tokio::test]
    async fn transcript_controls_replace_prompt_area() {
        let mut app = App::new();
        app.state.insert_str("draft");
        app.state.open_latest_assistant_transcript();
        let area = Rect::new(0, 0, 80, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("Esc to exit"));
        assert!(text.contains("Ctrl+N to show more"));
        assert!(!text.contains("draft"));
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg == super::super::theme::APP_BG)
        );
    }

    #[tokio::test]
    async fn plan_action_chooser_replaces_prompt_editor() {
        let mut app = App::new();
        app.state.set_input_mode(crate::state::InputMode::Plan);
        app.state.plan.start_session("session-a");
        app.state
            .plan
            .review_submitted_plan(crate::plan::PlanDocument::new(
                "session-a".to_string(),
                "plan".to_string(),
                "plan.md".into(),
                None,
                "# Plan\nDo it".to_string(),
            ));
        app.state.stats.context_token_estimate = 25_000;
        app.state.stats.context_window = 100_000;
        let area = Rect::new(0, 0, 100, 7);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Implement this plan?"
        );
        assert_eq!(
            char_index(&row_text(&buffer, area, 1), "Implement"),
            Some(usize::from(CHOOSER_OPTION_LABEL_COLUMN))
        );
        assert!(row_is_blank(&buffer, area, 2));
        let implement_row = row_text(&buffer, area, 3);
        let clear_row = row_text(&buffer, area, 4);
        let stay_row = row_text(&buffer, area, 5);
        assert!(implement_row.starts_with("→ 1. Yes, implement this plan"));
        assert!(implement_row.contains("Switch to Default and start coding."));
        assert!(clear_row.starts_with("  2. Yes, clear context and implement"));
        assert!(clear_row.contains("Fresh thread. Context: 25% used."));
        assert!(stay_row.starts_with("  3. No, stay in Plan mode"));
        assert!(stay_row.contains("Continue planning with the model."));
        assert_eq!(
            char_index(&implement_row, "Switch"),
            char_index(&clear_row, "Fresh"),
            "plan descriptions should share a fixed column",
        );
        assert_eq!(
            char_index(&implement_row, "Switch"),
            char_index(&stay_row, "Continue")
        );
        assert!(row_is_blank(&buffer, area, 6));
        assert!(!implement_row.contains("Plan >"));
        assert!(!implement_row.contains("What are we planning?"));
        assert_eq!(buffer[(0, 3)].symbol(), "→");
        assert_eq!(buffer[(0, 3)].fg, super::super::theme::ACCENT);
        assert!(
            buffer[(0, 3)]
                .modifier
                .contains(ratatui::style::Modifier::BOLD)
        );
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg != super::super::theme::HIGHLIGHT_BG)
        );
        assert!(prompt_background_fills(&buffer));
    }

    #[tokio::test]
    async fn permission_request_replaces_streaming_prompt_controls_with_numbered_options() {
        let mut app = App::new();
        app.state.begin_stream();
        let (respond_to, _response) = tokio::sync::oneshot::channel();
        app.state.enqueue_permission_request(
            cersei::tools::permissions::PermissionRequest {
                id: "call-1".to_string(),
                session_id: "session-a".to_string(),
                permission_scope_id: "scope-a".to_string(),
                working_dir: std::env::current_dir().unwrap_or_default(),
                tool_name: "Edit".to_string(),
                tool_category: cersei::tools::ToolCategory::FileSystem,
                permission_level: cersei::tools::PermissionLevel::Write,
                tool_input: serde_json::json!({ "file_path": "sample.txt" }),
                targets: vec![cersei::tools::permissions::PermissionTarget::path(
                    "sample.txt",
                    cersei::tools::permissions::PathAccess::Write,
                )],
                preview: None,
                description: "edit file".to_string(),
            },
            respond_to,
        );
        let area = Rect::new(0, 0, 100, 7);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Allow changes in sample.txt"
        );
        assert_eq!(
            char_index(&row_text(&buffer, area, 1), "Allow"),
            Some(usize::from(CHOOSER_OPTION_LABEL_COLUMN))
        );
        assert!(row_is_blank(&buffer, area, 2));
        let allow_once_row = row_text(&buffer, area, 3);
        let allow_session_row = row_text(&buffer, area, 4);
        let deny_row = row_text(&buffer, area, 5);
        assert!(allow_once_row.starts_with("→ 1. Allow once"));
        assert!(allow_once_row.contains("Approve this request."));
        assert!(allow_session_row.starts_with("  2. Allow session"));
        assert!(allow_session_row.contains("Approve matching requests this session."));
        assert!(deny_row.starts_with("  3. Deny"));
        assert!(deny_row.contains("Block this request."));
        assert_eq!(
            char_index(&allow_once_row, "Approve"),
            char_index(&allow_session_row, "Approve"),
            "permission descriptions should share a fixed column",
        );
        assert_eq!(
            char_index(&allow_once_row, "Approve"),
            char_index(&deny_row, "Block")
        );
        assert!(row_is_blank(&buffer, area, 6));
        assert!(!allow_once_row.contains("Ctrl-C to cancel"));
        assert_eq!(buffer[(0, 3)].symbol(), "→");
        assert_eq!(buffer[(0, 3)].fg, super::super::theme::ACCENT);
        assert!(
            buffer[(0, 3)]
                .modifier
                .contains(ratatui::style::Modifier::BOLD)
        );
        assert_eq!(buffer[(4, 4)].fg, super::super::theme::TEXT);
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg != super::super::theme::HIGHLIGHT_BG)
        );
        assert!(prompt_background_fills(&buffer));
    }
}
