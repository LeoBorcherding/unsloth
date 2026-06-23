use std::borrow::Cow;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Position, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};
use ratatui_textarea::DataCursor;

use crate::app::App;
use crate::state::{
    ActiveRequest, InputMode, Overlay, PendingPermissionRequest, PermissionApprovalAction,
    PlanAction, PlanActionChooser, PlanControlFocus, PromptEditor, TranscriptExpansion,
};

use super::{
    action_chooser::{ActionChoice, action_chooser_height, render_action_chooser},
    layout::{
        PROMPT_HEIGHT, PROMPT_MAX_HEIGHT, PROMPT_VERTICAL_PADDING, prompt_layout_with_gutter,
    },
    text::wrap::{WrapOptions, adaptive_wrap_line},
    theme::{
        ACCENT, APP_BG, PROMPT_BG, SUBTLE_TEXT, TEXT, bash_prompt_marker_style, cursor_style,
        input_border_style, prompt_marker_style, prompt_style,
    },
};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";
const USER_REQUEST_PLACEHOLDER: &str = "Reply and press Enter";
const PLAN_PLACEHOLDER: &str = "What are we planning?";
const BASH_PLACEHOLDER: &str = "Type your command...";
const PROMPT_BORDER_SYMBOL: &str = "▌";
const PROMPT_BORDER_WIDTH: u16 = 1;
const PROMPT_LEFT_PADDING: u16 = 1;
const USER_REQUEST_ROW_OFFSET: u16 = 2;
const USER_REQUEST_MARKER_WIDTH: u16 = 2;

pub(super) fn prompt_area_height(app: &App, prompt_width: u16) -> u16 {
    if permission_action_chooser_is_visible(app) {
        action_chooser_height(PermissionApprovalAction::actions().len())
    } else if user_request_action_chooser_is_visible(app) {
        user_request_area_height(app, prompt_width)
    } else if plan_action_chooser_is_visible(app) {
        plan_review_area_height(app, prompt_width)
    } else if plan_view_control_is_visible(app) {
        plan_view_control_area_height(app, prompt_width)
    } else {
        prompt_height_for_editor_rows(prompt_editor_line_count(
            &app.state.prompt,
            prompt_width,
            app.state.input_mode(),
        ))
    }
}

pub(super) const fn prompt_area_width(root_width: u16, prompt_full_width: bool) -> u16 {
    if prompt_full_width {
        root_width
    } else {
        root_width.saturating_sub(2)
    }
}

pub(super) fn prompt_area_uses_full_width(app: &App) -> bool {
    permission_action_chooser_is_visible(app)
        || user_request_action_chooser_is_visible(app)
        || plan_action_chooser_is_visible(app)
        || plan_view_control_is_visible(app)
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

    if let Some(request) = app.state.transcript.active_user_request()
        && user_request_action_chooser_is_visible(app)
    {
        render_user_request_action_chooser(
            request,
            &app.state.prompt,
            app.state.view.cursor_visible,
            area,
            buf,
        );
        return;
    }

    if let Some(action) = app.state.plan.review_action()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
    {
        render_plan_review_area(app, action, area, buf);
        return;
    }

    if plan_view_control_is_visible(app) {
        render_plan_view_control_area(app, area, buf);
        return;
    }

    render_prompt_input(app, area, buf);
}

pub(super) fn prompt_cursor_position(app: &App, area: Rect) -> Option<Position> {
    if !app.state.view.cursor_visible
        || app.state.view.overlay.is_open()
        || app.state.view.is_streaming
        || app.state.transcript.transcript_expansion_is_open()
        || app.state.permissions.current().is_some()
        || app.state.transcript.active_user_request().is_some()
        || app.state.plan.review_action().is_some()
        || plan_view_control_is_visible(app)
    {
        return None;
    }

    prompt_input_cursor_position(app, area)
}

fn render_prompt_input(app: &App, area: Rect, buf: &mut Buffer) {
    render_prompt_input_with_cursor(app, area, app.state.view.cursor_visible, buf);
}

fn render_prompt_input_with_cursor(
    app: &App,
    area: Rect,
    cursor_blink_visible: bool,
    buf: &mut Buffer,
) {
    let input_mode = app.state.input_mode();
    render_prompt_border(area, input_mode, buf);
    let marker = prompt_marker(input_mode);
    let inline_prompt = prompt_uses_inline_marker(input_mode)
        && !app.state.prompt.is_empty()
        && !app.state.view.is_streaming
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_));
    let gutter_width = if inline_prompt {
        prompt_content_gutter_width()
    } else {
        prompt_gutter_width(input_mode)
    };
    let editor_width = area.width.saturating_sub(gutter_width);
    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.visual_line_count(editor_width),
        _ if inline_prompt => prompt_inline_line_count(&app.state.prompt, editor_width, input_mode),
        _ => app.state.prompt.visual_line_count(editor_width),
    };
    let (marker_y, editor_area) = prompt_layout_with_gutter(area, line_count, gutter_width);
    if !inline_prompt {
        render_prompt_marker(
            area,
            marker_y,
            marker,
            prompt_marker_style_for(input_mode),
            buf,
        );
    }

    let answering_user_request = !app.state.transcript.active_requests().is_empty();
    if app.state.view.is_streaming && !answering_user_request {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style())).render(editor_area, buf);
        return;
    }

    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_prompt_editor(&commands.filter, editor_area, cursor_blink_visible, buf);
        return;
    }

    let cursor_visible = cursor_blink_visible && !app.state.view.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(
            editor_area,
            cursor_visible,
            &prompt_placeholder(app, input_mode, answering_user_request),
            buf,
        );
        return;
    }

    if inline_prompt {
        render_prompt_editor_with_inline_marker(
            &app.state.prompt,
            editor_area,
            input_mode,
            cursor_visible,
            buf,
        );
    } else {
        render_prompt_editor(&app.state.prompt, editor_area, cursor_visible, buf);
    }
}

fn prompt_input_cursor_position(app: &App, area: Rect) -> Option<Position> {
    if area.is_empty() {
        return None;
    }

    let input_mode = app.state.input_mode();
    let inline_prompt = prompt_uses_inline_marker(input_mode)
        && !app.state.prompt.is_empty()
        && !app.state.view.is_streaming
        && !matches!(app.state.view.overlay, Overlay::CommandMenu(_));
    let gutter_width = if inline_prompt {
        prompt_content_gutter_width()
    } else {
        prompt_gutter_width(input_mode)
    };
    let editor_width = area.width.saturating_sub(gutter_width).max(1);
    let line_count = if inline_prompt {
        prompt_inline_line_count(&app.state.prompt, editor_width, input_mode)
    } else {
        app.state.prompt.visual_line_count(editor_width)
    };
    let (_marker_y, editor_area) = prompt_layout_with_gutter(area, line_count, gutter_width);

    if app.state.prompt.is_empty() {
        return Some(Position {
            x: editor_area.x,
            y: editor_area.y,
        });
    }

    if inline_prompt {
        inline_prompt_cursor_position(&app.state.prompt, editor_area, input_mode)
    } else {
        editor_cursor_position(&app.state.prompt, editor_area)
    }
}

fn plan_review_area_height(app: &App, prompt_width: u16) -> u16 {
    action_chooser_height(PlanActionChooser::actions().len()).saturating_add(
        prompt_height_for_editor_rows(prompt_editor_line_count(
            &app.state.prompt,
            prompt_width,
            app.state.input_mode(),
        )),
    )
}

fn plan_view_control_area_height(app: &App, prompt_width: u16) -> u16 {
    action_chooser_height(1).saturating_add(prompt_height_for_editor_rows(
        prompt_editor_line_count(&app.state.prompt, prompt_width, app.state.input_mode()),
    ))
}

fn user_request_area_height(app: &App, prompt_width: u16) -> u16 {
    let Some(request) = app.state.transcript.active_user_request() else {
        return PROMPT_HEIGHT;
    };
    let editor_rows = user_request_editor_rows(&app.state.prompt, prompt_width);
    if request.current_display_option_count() == 0 {
        return editor_rows.saturating_add(6);
    }
    let option_rows = u16::try_from(request.current_display_option_count()).unwrap_or(u16::MAX);
    if request.notes_visible() {
        option_rows.saturating_add(editor_rows).saturating_add(7)
    } else {
        option_rows.saturating_add(6)
    }
}

fn prompt_height_for_editor_rows(rows: usize) -> u16 {
    u16::try_from(rows.max(1))
        .unwrap_or(u16::MAX)
        .saturating_add(PROMPT_VERTICAL_PADDING)
        .clamp(PROMPT_HEIGHT, PROMPT_MAX_HEIGHT)
}

fn prompt_editor_line_count(
    prompt: &PromptEditor,
    prompt_width: u16,
    input_mode: InputMode,
) -> usize {
    if prompt_uses_inline_marker(input_mode) && !prompt.is_empty() {
        let content_width = prompt_width.saturating_sub(prompt_content_gutter_width());
        return prompt_inline_line_count(prompt, content_width, input_mode);
    }

    prompt.visual_line_count(prompt_editor_width(prompt_width, input_mode))
}

fn prompt_editor_width(prompt_width: u16, input_mode: InputMode) -> u16 {
    prompt_width.saturating_sub(prompt_gutter_width(input_mode))
}

const fn prompt_content_gutter_width() -> u16 {
    PROMPT_BORDER_WIDTH.saturating_add(PROMPT_LEFT_PADDING)
}

fn prompt_gutter_width(input_mode: InputMode) -> u16 {
    let marker = prompt_marker(input_mode);
    PROMPT_BORDER_WIDTH
        .saturating_add(PROMPT_LEFT_PADDING)
        .saturating_add(marker_width(marker))
}

fn user_request_editor_rows(prompt: &PromptEditor, prompt_width: u16) -> u16 {
    let editor_width = prompt_width
        .saturating_sub(USER_REQUEST_ROW_OFFSET)
        .saturating_sub(USER_REQUEST_MARKER_WIDTH);
    u16::try_from(prompt.visual_line_count(editor_width).max(1)).unwrap_or(u16::MAX)
}

fn bounded_user_request_editor_rows(prompt: &PromptEditor, area: Rect, row: u16) -> u16 {
    user_request_editor_rows(prompt, area.width)
        .min(area.height.saturating_sub(row.saturating_add(1)))
}

fn render_user_request_action_chooser(
    request: &ActiveRequest,
    prompt: &PromptEditor,
    cursor_visible: bool,
    area: Rect,
    buf: &mut Buffer,
) {
    render_user_request_text(
        &user_request_title(request),
        area,
        1,
        request_title_style(),
        buf,
    );
    if let Some(question) = request.current_question_prompt() {
        render_user_request_text(question, area, 2, prompt_style().fg(TEXT), buf);
    }

    let option_count = request.current_display_option_count();
    if option_count == 0 {
        render_user_request_answer_editor(
            prompt,
            "Type your answer (optional)",
            cursor_visible,
            area,
            4,
            bounded_user_request_editor_rows(prompt, area, 4),
            buf,
        );
        render_user_request_footer(request, area, buf);
        return;
    }

    render_user_request_options(request, area, buf);
    if request.notes_visible() {
        let notes_row = u16::try_from(option_count)
            .unwrap_or(u16::MAX)
            .saturating_add(5);
        render_user_request_answer_editor(
            prompt,
            "Add notes",
            cursor_visible,
            area,
            notes_row,
            bounded_user_request_editor_rows(prompt, area, notes_row),
            buf,
        );
    }
    render_user_request_footer(request, area, buf);
}

fn render_user_request_options(request: &ActiveRequest, area: Rect, buf: &mut Buffer) {
    let choices = request.current_choices();
    let mut rows = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| {
            (
                display_option_label(&choice.label, index),
                choice.description.clone(),
                index,
            )
        })
        .collect::<Vec<_>>();
    if !choices.is_empty() {
        rows.push((
            "None of the above".to_string(),
            "Optionally, add details in notes (tab).".to_string(),
            choices.len(),
        ));
    }
    let label_width = rows
        .iter()
        .enumerate()
        .map(|(display_index, (label, _, _))| numbered_label(display_index, label).chars().count())
        .max()
        .unwrap_or_default();
    let selected = request.selected_current_option_indices();
    let highlighted = request.highlighted_option_index();
    for (display_index, (label, description, option_index)) in rows.iter().enumerate() {
        let row = u16::try_from(display_index)
            .unwrap_or(u16::MAX)
            .saturating_add(4);
        if row >= area.height {
            break;
        }
        let is_highlighted = display_index == highlighted;
        let is_selected = selected.contains(option_index);
        render_user_request_option_row(
            UserRequestOptionRow {
                display_index,
                label,
                description,
                label_width,
                highlighted: is_highlighted,
                selected: is_selected,
            },
            area,
            row,
            buf,
        );
    }
}

#[derive(Clone, Copy)]
struct UserRequestOptionRow<'a> {
    display_index: usize,
    label: &'a str,
    description: &'a str,
    label_width: usize,
    highlighted: bool,
    selected: bool,
}

fn render_user_request_option_row(
    option: UserRequestOptionRow<'_>,
    area: Rect,
    row: u16,
    buf: &mut Buffer,
) {
    let marker = if option.highlighted {
        "→ "
    } else if option.selected {
        "✓ "
    } else {
        "  "
    };
    let marker_style = if option.highlighted || option.selected {
        request_title_style()
    } else {
        prompt_style().fg(TEXT)
    };
    let label_style = if option.highlighted {
        request_title_style()
    } else {
        prompt_style().fg(TEXT)
    };
    let description_style = if option.highlighted {
        prompt_style().fg(ACCENT)
    } else {
        prompt_style().fg(SUBTLE_TEXT)
    };
    let numbered = numbered_label(option.display_index, option.label);
    let padding = option
        .label_width
        .saturating_sub(numbered.chars().count())
        .saturating_add(2);
    let line = Line::from(vec![
        Span::styled(marker.to_string(), marker_style),
        Span::styled(numbered, label_style),
        Span::styled(" ".repeat(padding), prompt_style()),
        Span::styled(option.description.to_string(), description_style),
    ]);
    render_user_request_line(line, area, row, buf);
}

fn render_user_request_answer_editor(
    prompt: &PromptEditor,
    placeholder: &str,
    cursor_visible: bool,
    area: Rect,
    row: u16,
    height: u16,
    buf: &mut Buffer,
) {
    if row >= area.height || height == 0 {
        return;
    }

    let marker_area = user_request_row_rect(area, row).intersection(area);
    Paragraph::new(Span::styled("> ", request_title_style())).render(marker_area, buf);
    let editor_area = Rect::new(
        marker_area.x.saturating_add(2),
        marker_area.y,
        marker_area.width.saturating_sub(2),
        height,
    );
    if prompt.is_empty() {
        if cursor_visible {
            Paragraph::new(Span::styled(" ", cursor_style()))
                .render(Rect::new(editor_area.x, editor_area.y, 1, 1), buf);
        }
        Paragraph::new(Span::styled(placeholder, prompt_style().fg(SUBTLE_TEXT))).render(
            Rect::new(
                editor_area.x.saturating_add(1),
                editor_area.y,
                editor_area.width.saturating_sub(1),
                1,
            ),
            buf,
        );
    } else {
        render_prompt_editor(prompt, editor_area, cursor_visible, buf);
    }
}

fn render_user_request_footer(request: &ActiveRequest, area: Rect, buf: &mut Buffer) {
    if area.height == 0 {
        return;
    }
    let footer = user_request_footer(request);
    Paragraph::new(user_request_footer_line(&footer)).render(
        user_request_text_rect(area, area.height.saturating_sub(1)),
        buf,
    );
}

fn user_request_title(request: &ActiveRequest) -> String {
    let answer_status = if request.all_answers_committed() {
        "all answered".to_string()
    } else {
        format!("{} unanswered", request.unanswered_count())
    };
    format!(
        "Question {}/{} ({answer_status})",
        request.current_question_index().saturating_add(1),
        request.question_count()
    )
}

fn user_request_footer(request: &ActiveRequest) -> String {
    let submit = if request.all_answers_committed()
        || (request.question_count() > 1 && request.is_on_last_question())
    {
        "enter to submit all"
    } else {
        "enter to submit answer"
    };
    if request.notes_visible() {
        return format!("tab or esc to clear notes | {submit}");
    }
    let nav = (request.question_count() > 1).then_some("←/→ to navigate questions");
    if request.current_display_option_count() > 0 {
        return [
            "tab to add notes",
            submit,
            nav.unwrap_or(""),
            "esc to interrupt",
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    }
    [submit, nav.unwrap_or(""), "esc to interrupt"]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" | ")
}

fn user_request_footer_line(footer: &str) -> Line<'static> {
    let mut spans = Vec::new();
    let mut plain_start = 0;
    let mut index = 0;
    while index < footer.len() {
        if let Some((key, style)) = footer_key_at(footer, index) {
            if plain_start < index {
                spans.push(Span::styled(
                    footer[plain_start..index].to_string(),
                    prompt_style().fg(SUBTLE_TEXT),
                ));
            }
            spans.push(Span::styled(key.to_string(), style));
            index += key.len();
            plain_start = index;
            continue;
        }

        let Some(ch) = footer[index..].chars().next() else {
            break;
        };
        index += ch.len_utf8();
    }

    if plain_start < footer.len() {
        spans.push(Span::styled(
            footer[plain_start..].to_string(),
            prompt_style().fg(SUBTLE_TEXT),
        ));
    }

    Line::from(spans)
}

fn footer_key_at(footer: &str, index: usize) -> Option<(&'static str, Style)> {
    for key in ["tab", "enter", "esc"] {
        let tail = &footer[index..];
        if tail.starts_with(key)
            && footer_key_boundary(footer[..index].chars().next_back())
            && footer_key_boundary(footer[index + key.len()..].chars().next())
        {
            return Some((key, footer_key_style()));
        }
    }
    None
}

fn footer_key_boundary(ch: Option<char>) -> bool {
    match ch {
        Some(ch) => !ch.is_ascii_alphanumeric(),
        None => true,
    }
}

fn footer_key_style() -> Style {
    prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD)
}

fn request_title_style() -> Style {
    prompt_style().fg(ACCENT).add_modifier(Modifier::BOLD)
}

fn display_option_label(label: &str, index: usize) -> String {
    if index == 0 && !label.to_ascii_lowercase().contains("recommended") {
        format!("{label} (Recommended)")
    } else {
        label.to_string()
    }
}

fn numbered_label(index: usize, label: &str) -> String {
    format!("{}. {label}", index.saturating_add(1))
}

fn render_user_request_text(text: &str, area: Rect, row: u16, style: Style, buf: &mut Buffer) {
    Paragraph::new(Span::styled(text.to_string(), style))
        .render(user_request_text_rect(area, row), buf);
}

fn render_user_request_line(line: Line<'static>, area: Rect, row: u16, buf: &mut Buffer) {
    Paragraph::new(line).render(user_request_row_rect(area, row), buf);
}

fn user_request_row_rect(area: Rect, row: u16) -> Rect {
    let x_offset = USER_REQUEST_ROW_OFFSET.min(area.width);
    Rect::new(
        area.x.saturating_add(x_offset),
        area.y.saturating_add(row),
        area.width.saturating_sub(x_offset),
        1,
    )
}

fn user_request_text_rect(area: Rect, row: u16) -> Rect {
    let row_area = user_request_row_rect(area, row);
    let x_offset = USER_REQUEST_MARKER_WIDTH.min(row_area.width);
    Rect::new(
        row_area.x.saturating_add(x_offset),
        row_area.y,
        row_area.width.saturating_sub(x_offset),
        row_area.height,
    )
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
        .map(|action| ActionChoice {
            label: action.label(),
            description: Cow::Borrowed(permission_action_description(*action)),
            selected: *action == selected,
        })
        .collect::<Vec<_>>();
    let title = request.title();
    render_action_chooser(&title, &options, area, buf);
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
        .map(|(index, option)| ActionChoice {
            label: plan_action_label(*option, app.state.plan.is_view_open()),
            description: plan_action_description(*option, app.state.plan.is_view_open()),
            selected: index == action.selected_index(),
        })
        .collect::<Vec<_>>();
    render_action_chooser("Plan is ready", &options, area, buf);
}

fn render_plan_review_area(app: &App, action: &PlanActionChooser, area: Rect, buf: &mut Buffer) {
    let chooser_height = action_chooser_height(PlanActionChooser::actions().len()).min(area.height);
    let chooser = Rect::new(area.x, area.y, area.width, chooser_height);
    render_plan_action_chooser(app, action, chooser, buf);

    let prompt_y = area.y.saturating_add(chooser_height);
    if prompt_y < area.bottom() {
        let cursor_visible = app.state.plan.control_focus() == PlanControlFocus::Prompt
            && app.state.view.cursor_visible;
        render_prompt_input_with_cursor(
            app,
            Rect::new(area.x, prompt_y, area.width, area.bottom() - prompt_y),
            cursor_visible,
            buf,
        );
    }
}

fn render_plan_view_control_area(app: &App, area: Rect, buf: &mut Buffer) {
    let chooser_height = action_chooser_height(1).min(area.height);
    let chooser = Rect::new(area.x, area.y, area.width, chooser_height);
    render_action_chooser(
        "Plan view",
        &[ActionChoice {
            label: "Back to the chat Ctrl+P",
            description: Cow::Borrowed("Return to chat."),
            selected: app.state.plan.control_focus() == PlanControlFocus::Actions,
        }],
        chooser,
        buf,
    );

    let prompt_y = area.y.saturating_add(chooser_height);
    if prompt_y < area.bottom() {
        let cursor_visible = app.state.plan.control_focus() == PlanControlFocus::Prompt
            && app.state.view.cursor_visible;
        render_prompt_input_with_cursor(
            app,
            Rect::new(area.x, prompt_y, area.width, area.bottom() - prompt_y),
            cursor_visible,
            buf,
        );
    }
}

fn plan_action_label(action: PlanAction, plan_view_open: bool) -> &'static str {
    match action {
        PlanAction::Implement => "Confirm and implement",
        PlanAction::SaveAndStop => "Save the plan and stop",
        PlanAction::ViewPlan if plan_view_open => "Back to the chat Ctrl+P",
        PlanAction::ViewPlan => "View entire plan Ctrl+P",
    }
}

fn plan_action_description(action: PlanAction, plan_view_open: bool) -> Cow<'static, str> {
    match action {
        PlanAction::Implement => Cow::Borrowed("Switch to Default and start coding."),
        PlanAction::SaveAndStop => Cow::Borrowed("Save without starting implementation."),
        PlanAction::ViewPlan if plan_view_open => Cow::Borrowed("Return to inline review."),
        PlanAction::ViewPlan => Cow::Borrowed("Show every plan section."),
    }
}

fn permission_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_some()
        && !app.state.view.overlay.is_open()
}

fn user_request_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_none()
        && !app.state.view.overlay.is_open()
        && app.state.transcript.active_user_request().is_some()
}

fn plan_action_chooser_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_none()
        && app.state.transcript.active_user_request().is_none()
        && app.state.plan.review_action().is_some()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
}

fn plan_view_control_is_visible(app: &App) -> bool {
    !app.state.transcript.transcript_expansion_is_open()
        && app.state.permissions.current().is_none()
        && app.state.transcript.active_user_request().is_none()
        && app.state.plan.review_action().is_none()
        && app.state.plan.is_view_open()
        && !app.state.view.is_streaming
        && !app.state.view.overlay.is_open()
}

fn render_prompt_border(area: Rect, input_mode: InputMode, buf: &mut Buffer) {
    if area.width == 0 {
        return;
    }

    let style = prompt_border_style_for(input_mode).bg(PROMPT_BG);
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

fn prompt_border_style_for(mode: InputMode) -> Style {
    match mode {
        InputMode::Bash => bash_prompt_marker_style(),
        InputMode::Plan => prompt_marker_style(),
        InputMode::Chat => input_border_style(),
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

fn render_prompt_editor_with_inline_marker(
    editor: &PromptEditor,
    area: Rect,
    input_mode: InputMode,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    let lines = prompt_inline_lines(editor, area.width, input_mode, cursor_visible);
    let first_visible = lines.len().saturating_sub(usize::from(area.height));
    Paragraph::new(
        lines
            .into_iter()
            .skip(first_visible)
            .take(usize::from(area.height))
            .collect::<Vec<_>>(),
    )
    .render(area, buf);
}

fn prompt_inline_line_count(
    editor: &PromptEditor,
    content_width: u16,
    input_mode: InputMode,
) -> usize {
    prompt_inline_lines(editor, content_width, input_mode, false)
        .len()
        .max(1)
}

fn prompt_inline_lines(
    editor: &PromptEditor,
    content_width: u16,
    input_mode: InputMode,
    cursor_visible: bool,
) -> Vec<Line<'static>> {
    let DataCursor(cursor_row, cursor_col) = editor.textarea().cursor();
    let options = WrapOptions::new(usize::from(content_width.max(1)));
    editor
        .textarea()
        .lines()
        .iter()
        .enumerate()
        .flat_map(|(row, text)| {
            let cursor_col = (cursor_visible && row == cursor_row).then_some(cursor_col);
            let line = prompt_inline_source_line(text, row == 0, input_mode, cursor_col);
            adaptive_wrap_line(&line, &options)
        })
        .collect()
}

fn inline_prompt_cursor_position(
    editor: &PromptEditor,
    area: Rect,
    input_mode: InputMode,
) -> Option<Position> {
    let DataCursor(cursor_row, cursor_col) = editor.textarea().cursor();
    let width = usize::from(area.width.max(1));
    let mut visual_row = 0usize;
    let marker_width = marker_width(prompt_marker(input_mode));
    for (row, text) in editor.textarea().lines().iter().enumerate() {
        let prefix_width = if row == 0 {
            usize::from(marker_width)
        } else {
            0
        };
        if row == cursor_row {
            let before_cursor = chars_prefix(text, cursor_col);
            let cursor_offset =
                prefix_width.saturating_add(usize::from(before_cursor.cell_width()));
            visual_row = visual_row.saturating_add(cursor_offset / width);
            let column = cursor_offset % width;
            return visible_cursor_position(
                area,
                visual_row,
                column,
                prompt_inline_line_count(editor, area.width, input_mode),
            );
        }
        visual_row = visual_row.saturating_add(prompt_line_visual_rows(
            text,
            width.saturating_sub(prefix_width).max(1),
        ));
    }
    None
}

fn editor_cursor_position(editor: &PromptEditor, area: Rect) -> Option<Position> {
    let DataCursor(cursor_row, cursor_col) = editor.textarea().cursor();
    let width = usize::from(area.width.max(1));
    let mut visual_row = 0usize;
    for (row, text) in editor.textarea().lines().iter().enumerate() {
        if row == cursor_row {
            let before_cursor = chars_prefix(text, cursor_col);
            let cursor_offset = usize::from(before_cursor.cell_width());
            visual_row = visual_row.saturating_add(cursor_offset / width);
            let column = cursor_offset % width;
            return visible_cursor_position(
                area,
                visual_row,
                column,
                editor.visual_line_count(area.width),
            );
        }
        visual_row = visual_row.saturating_add(prompt_line_visual_rows(text, width));
    }
    None
}

fn visible_cursor_position(
    area: Rect,
    visual_row: usize,
    column: usize,
    total_visual_rows: usize,
) -> Option<Position> {
    let first_visible = total_visual_rows.saturating_sub(usize::from(area.height));
    if visual_row < first_visible {
        return None;
    }
    let visible_row = visual_row - first_visible;
    if visible_row >= usize::from(area.height) {
        return None;
    }
    Some(Position {
        x: area
            .x
            .saturating_add(u16::try_from(column).unwrap_or(u16::MAX)),
        y: area
            .y
            .saturating_add(u16::try_from(visible_row).unwrap_or(u16::MAX)),
    })
}

fn chars_prefix(text: &str, char_count: usize) -> &str {
    let end = byte_index_for_char(text, char_count);
    &text[..end]
}

fn prompt_line_visual_rows(text: &str, width: usize) -> usize {
    let width = width.max(1);
    let cell_width = usize::from(text.cell_width());
    if text.is_empty() || cell_width <= width {
        1
    } else {
        cell_width.div_ceil(width)
    }
}

fn prompt_inline_source_line(
    text: &str,
    include_marker: bool,
    input_mode: InputMode,
    cursor_col: Option<usize>,
) -> Line<'static> {
    let mut spans = Vec::new();
    if include_marker {
        spans.push(Span::styled(
            prompt_marker(input_mode).to_string(),
            prompt_marker_style_for(input_mode),
        ));
    }
    spans.extend(prompt_text_spans(text, cursor_col));
    Line::from(spans)
}

fn prompt_text_spans(text: &str, cursor_col: Option<usize>) -> Vec<Span<'static>> {
    let style = prompt_style().fg(TEXT);
    let Some(cursor_col) = cursor_col else {
        return vec![Span::styled(text.to_string(), style)];
    };

    let cursor_start = byte_index_for_char(text, cursor_col);
    let cursor_end = byte_index_for_char(text, cursor_col.saturating_add(1));
    let mut spans = Vec::new();
    if cursor_start > 0 {
        spans.push(Span::styled(text[..cursor_start].to_string(), style));
    }
    spans.push(Span::styled(
        text.get(cursor_start..cursor_end)
            .filter(|part| !part.is_empty())
            .unwrap_or(" ")
            .to_string(),
        cursor_style(),
    ));
    if cursor_end < text.len() {
        spans.push(Span::styled(text[cursor_end..].to_string(), style));
    }
    spans
}

fn byte_index_for_char(text: &str, col: usize) -> usize {
    text.char_indices()
        .nth(col)
        .map_or(text.len(), |(index, _)| index)
}

fn prompt_uses_inline_marker(input_mode: InputMode) -> bool {
    matches!(input_mode, InputMode::Plan | InputMode::Bash)
}

fn render_empty_prompt(area: Rect, cursor_visible: bool, placeholder: &str, buf: &mut Buffer) {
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
        InputMode::Plan => "Plan > ",
        InputMode::Bash => "Bash ! ",
    }
}

fn prompt_placeholder(
    app: &App,
    mode: InputMode,
    answering_user_request: bool,
) -> Cow<'static, str> {
    if answering_user_request {
        let title = app
            .state
            .transcript
            .active_user_request()
            .map(ActiveRequest::title)
            .filter(|title| !title.trim().is_empty())
            .unwrap_or_else(|| USER_REQUEST_PLACEHOLDER.to_string());
        return Cow::Owned(title);
    }
    match mode {
        InputMode::Chat => Cow::Borrowed(PROMPT_PLACEHOLDER),
        InputMode::Plan => Cow::Borrowed(PLAN_PLACEHOLDER),
        InputMode::Bash => Cow::Borrowed(BASH_PLACEHOLDER),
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

    use crate::{
        app::App,
        commands::CommandPalette,
        state::{Overlay, ToolStartedUpdate},
    };

    use super::*;

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    fn row_is_blank(buffer: &Buffer, area: Rect, row: u16) -> bool {
        (area.x..area.right()).all(|column| buffer[(column, row)].symbol() == " ")
    }

    fn char_index(value: &str, needle: &str) -> Option<usize> {
        value
            .find(needle)
            .map(|byte_index| value[..byte_index].chars().count())
    }

    fn cell_x_for_text(buffer: &Buffer, area: Rect, row: u16, needle: &str) -> u16 {
        let index = char_index(&row_text(buffer, area, row), needle)
            .unwrap_or_else(|| panic!("expected row {row} to contain {needle:?}"));
        area.x
            .saturating_add(u16::try_from(index).expect("test row index should fit u16"))
    }

    fn assert_bold_key_cell(
        buffer: &Buffer,
        area: Rect,
        row: u16,
        needle: &str,
        color: ratatui::style::Color,
    ) {
        let x = cell_x_for_text(buffer, area, row, needle);
        assert_eq!(buffer[(x, row)].fg, color);
        assert!(buffer[(x, row)].modifier.contains(Modifier::BOLD));
    }

    fn prompt_background_fills(buffer: &Buffer) -> bool {
        buffer
            .content
            .iter()
            .all(|cell| cell.bg == super::super::theme::PROMPT_BG)
    }

    fn prompt_or_cursor_background_fills(buffer: &Buffer) -> bool {
        buffer.content.iter().all(|cell| {
            cell.bg == super::super::theme::PROMPT_BG || cell.bg == super::super::theme::ACCENT
        })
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
    async fn prompt_area_height_tracks_visible_prompt_rows() {
        let mut app = App::new();
        let width = prompt_area_width(80, false);

        assert_eq!(prompt_area_height(&app, width), PROMPT_HEIGHT);

        app.state.prompt.replace_text("one\ntwo\nthree");
        assert_eq!(prompt_area_height(&app, width), 5);

        app.state.prompt.replace_text("one");
        assert_eq!(prompt_area_height(&app, width), PROMPT_HEIGHT);
    }

    #[tokio::test]
    async fn prompt_area_height_uses_wrapped_rows_and_caps_height() {
        let mut app = App::new();
        let narrow_width = prompt_area_width(12, false);

        app.state.prompt.replace_text("hello world");
        assert_eq!(prompt_area_height(&app, narrow_width), 4);

        app.state.prompt.replace_text(
            &std::iter::repeat_n("line", 20)
                .collect::<Vec<_>>()
                .join("\n"),
        );
        assert_eq!(prompt_area_height(&app, narrow_width), PROMPT_MAX_HEIGHT);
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
    async fn prompt_border_uses_mode_color() {
        let area = Rect::new(0, 0, 40, 3);

        let mut plan_app = App::new();
        plan_app.state.set_input_mode(InputMode::Plan);
        let mut plan_buffer = Buffer::empty(area);
        render_prompt_area(&plan_app, area, &mut plan_buffer);

        assert_eq!(plan_buffer[(0, 1)].symbol(), PROMPT_BORDER_SYMBOL);
        assert_eq!(plan_buffer[(0, 1)].fg, super::super::theme::ACCENT);
        assert_eq!(plan_buffer[(0, 1)].bg, super::super::theme::PROMPT_BG);

        let mut bash_app = App::new();
        bash_app.state.set_input_mode(InputMode::Bash);
        let mut bash_buffer = Buffer::empty(area);
        render_prompt_area(&bash_app, area, &mut bash_buffer);

        assert_eq!(bash_buffer[(0, 1)].symbol(), PROMPT_BORDER_SYMBOL);
        assert_eq!(bash_buffer[(0, 1)].fg, super::super::theme::ORANGE);
        assert_eq!(bash_buffer[(0, 1)].bg, super::super::theme::PROMPT_BG);
    }

    #[tokio::test]
    async fn plan_prompt_marker_stays_on_first_text_row() {
        let mut app = App::new();
        app.state.set_input_mode(InputMode::Plan);
        app.state
            .prompt
            .replace_text("make a plan\nchanges are fine");
        let area = Rect::new(0, 0, 60, 4);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let first_row = row_text(&buffer, area, 1);
        let next_row = row_text(&buffer, area, 2);
        assert!(first_row.contains("Plan > make a plan"));
        assert_eq!(char_index(&next_row, "changes"), Some(2));
    }

    #[tokio::test]
    async fn bash_prompt_wrapped_rows_do_not_keep_marker_gutter() {
        let mut app = App::new();
        app.state.set_input_mode(InputMode::Bash);
        app.state.prompt.replace_text("one two three four five six");
        let area = Rect::new(0, 0, 17, 5);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let first_row = row_text(&buffer, area, 1);
        let next_row = row_text(&buffer, area, 2);
        assert!(first_row.contains("Bash ! one"));
        assert_eq!(char_index(&next_row, "two"), Some(2));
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
    async fn plan_review_actions_render_above_prompt_editor() {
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
        let area = Rect::new(0, 0, 100, 10);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Plan is ready"
        );
        assert!(row_is_blank(&buffer, area, 2));
        let implement_row = row_text(&buffer, area, 3);
        let save_row = row_text(&buffer, area, 4);
        let view_row = row_text(&buffer, area, 5);
        assert!(implement_row.starts_with("→ 1. Confirm and implement"));
        assert!(implement_row.contains("Switch to Default and start coding."));
        assert!(save_row.starts_with("  2. Save the plan and stop"));
        assert!(save_row.contains("Save without starting implementation."));
        assert!(view_row.starts_with("  3. View entire plan Ctrl+P"));
        assert!(view_row.contains("Show every plan section."));
        assert!(row_is_blank(&buffer, area, 6));
        assert!(row_text(&buffer, area, 8).contains("Plan >"));
        assert!(row_text(&buffer, area, 8).contains("What are we planning?"));
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg != super::super::theme::ACCENT)
        );
        assert!(prompt_or_cursor_background_fills(&buffer));
    }

    #[tokio::test]
    async fn plan_view_control_renders_above_prompt_editor() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state.plan.set_document(crate::plan::PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            "plan.md".into(),
            None,
            "# Plan\nDo it".to_string(),
        ));
        app.state.plan.open_view();
        let area = Rect::new(0, 0, 100, 8);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(row_text(&buffer, area, 1).trim(), "Plan view");
        assert!(row_is_blank(&buffer, area, 2));
        let back_row = row_text(&buffer, area, 3);
        assert!(back_row.starts_with("→ 1. Back to the chat Ctrl+P"));
        assert!(back_row.contains("Return to chat."));
        assert!(row_is_blank(&buffer, area, 4));
        assert!(row_text(&buffer, area, 6).contains('>'));
        assert!(row_text(&buffer, area, 6).contains("Type a prompt and press Enter"));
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
        assert!(row_is_blank(&buffer, area, 6));
        assert!(!allow_once_row.contains("Ctrl-C to cancel"));
        assert!(prompt_background_fills(&buffer));
    }

    #[tokio::test]
    async fn ask_user_choices_render_in_prompt_action_chooser() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "target_file",
                    "prompt": "Which file should I edit?",
                    "options": [
                        {"label": "Current file", "description": "Use the file already under discussion."},
                        {"label": "Nearest match", "description": "Use the closest codebase match."}
                    ]
                }]
            }),
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));
        let area = Rect::new(0, 0, 100, 9);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Question 1/1 (1 unanswered)"
        );
        assert_eq!(
            row_text(&buffer, area, 2).trim_start().trim_end(),
            "Which file should I edit?"
        );
        assert!(row_is_blank(&buffer, area, 3));
        let current_file_row = row_text(&buffer, area, 4);
        let nearest_match_row = row_text(&buffer, area, 5);
        let none_row = row_text(&buffer, area, 6);
        let footer_row = row_text(&buffer, area, 8);
        assert_eq!(
            char_index(&row_text(&buffer, area, 1), "Question"),
            char_index(&current_file_row, "1.")
        );
        assert_eq!(
            char_index(&row_text(&buffer, area, 2), "Which"),
            char_index(&current_file_row, "1.")
        );
        assert_eq!(
            char_index(&footer_row, "tab"),
            char_index(&current_file_row, "1.")
        );
        assert!(current_file_row.starts_with("  → 1. Current file (Recommended)"));
        assert!(current_file_row.contains("Use the file already under discussion."));
        assert!(nearest_match_row.starts_with("    2. Nearest match"));
        assert!(nearest_match_row.contains("Use the closest codebase match."));
        assert!(none_row.starts_with("    3. None of the above"));
        assert!(none_row.contains("Optionally, add details in notes (tab)."));
        assert!(footer_row.contains("tab to add notes"));
        assert!(footer_row.contains("enter to submit answer"));
        assert!(footer_row.contains("esc to interrupt"));
        assert_bold_key_cell(&buffer, area, 8, "tab", super::super::theme::ACCENT);
        assert_bold_key_cell(&buffer, area, 8, "enter", super::super::theme::ACCENT);
        assert_bold_key_cell(&buffer, area, 8, "esc", super::super::theme::ACCENT);
        assert!(prompt_background_fills(&buffer));
    }

    #[tokio::test]
    async fn ask_user_freeform_question_renders_as_prompt_placeholder() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "details",
                    "prompt": "What exact behavior should I preserve?"
                }]
            }),
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));
        let area = Rect::new(0, 0, 100, 10);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Question 1/1 (1 unanswered)"
        );
        assert_eq!(
            row_text(&buffer, area, 2).trim_start().trim_end(),
            "What exact behavior should I preserve?"
        );
        let prompt_row = row_text(&buffer, area, 4);
        assert!(prompt_row.contains('>'));
        assert!(prompt_row.contains("Type your answer (optional)"));
        assert!(row_text(&buffer, area, 9).contains("enter to submit answer"));
        assert!(prompt_or_cursor_background_fills(&buffer));
    }

    #[tokio::test]
    async fn ask_user_multi_question_renders_current_question_and_navigation() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [
                    {
                        "id": "provider",
                        "prompt": "Which provider are you testing right now?",
                        "options": [
                            {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                            {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."},
                            {"label": "Modal", "description": "Focuses on sandbox launch and model loading."}
                        ]
                    },
                    {
                        "id": "details",
                        "prompt": "What should I preserve?"
                    }
                ]
            }),
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));
        let area = Rect::new(0, 0, 120, 10);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Question 1/2 (2 unanswered)"
        );
        assert_eq!(
            row_text(&buffer, area, 2).trim_start().trim_end(),
            "Which provider are you testing right now?"
        );
        assert!(row_text(&buffer, area, 4).starts_with("  → 1. Both (Recommended)"));
        assert!(row_text(&buffer, area, 7).starts_with("    4. None of the above"));
        let footer = row_text(&buffer, area, 9);
        assert!(footer.contains("tab to add notes"));
        assert!(footer.contains("←/→ to navigate questions"));
    }

    #[tokio::test]
    async fn ask_user_all_answered_renders_submit_all_state() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [
                    {
                        "id": "provider",
                        "prompt": "Which provider are you testing right now?",
                        "options": [
                            {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                            {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."}
                        ]
                    },
                    {
                        "id": "details",
                        "prompt": "What should I preserve?"
                    }
                ]
            }),
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));
        app.state.transcript.commit_current_user_request_answer();
        app.state.transcript.move_to_next_user_request_question();
        app.state
            .transcript
            .set_current_user_request_freeform_answer("preserve flags".to_string());
        app.state.transcript.commit_current_user_request_answer();
        let area = Rect::new(0, 0, 120, 10);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        assert_eq!(
            row_text(&buffer, area, 1).trim_start().trim_end(),
            "Question 2/2 (all answered)"
        );
        let footer = row_text(&buffer, area, 9);
        assert!(footer.contains("enter to submit all"));
        assert!(!footer.contains("0 unanswered"));
    }

    #[tokio::test]
    async fn ask_user_notes_height_stays_compact_for_empty_note() {
        let mut app = App::new();
        app.state.begin_stream();
        app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "provider",
                    "prompt": "Which provider are you testing right now?",
                    "options": [
                        {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                        {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."},
                        {"label": "Modal", "description": "Focuses on sandbox launch and model loading."}
                    ]
                }]
            }),
            cersei::tools::ToolPresentation::new(cersei::tools::ToolDisplayKind::UserRequest),
        ));

        let width = prompt_area_width(120, true);
        let collapsed_height = prompt_area_height(&app, width);
        app.state.transcript.show_user_request_notes();
        let expanded_height = prompt_area_height(&app, width);

        assert_eq!(collapsed_height, 10);
        assert_eq!(expanded_height, 12);

        let area = Rect::new(0, 0, 120, expanded_height);
        let mut buffer = Buffer::empty(area);
        render_prompt_area(&app, area, &mut buffer);

        let notes_row = row_text(&buffer, area, 9);
        assert!(notes_row.contains('>'));
        assert!(notes_row.contains("Add notes"));
        assert!(row_is_blank(&buffer, area, 10));
        assert!(row_text(&buffer, area, 11).contains("tab or esc to clear notes"));
    }
}
