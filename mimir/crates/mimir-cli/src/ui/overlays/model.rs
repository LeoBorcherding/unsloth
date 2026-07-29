use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{ModelChoice, ModelOverlay, ModelOverlayMode};

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{accent_color, error_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    DIALOG_SELECTION_SYMBOL, empty_list_line, render_dialog_header, render_editor,
    render_field_label, render_modal_frame, render_selectable_list, selected_row_style,
};

const MODEL_DIALOG_WIDTH: u16 = 84;
const MODEL_DIALOG_HEIGHT: u16 = 22;
const EMPTY_MODEL_DIALOG_WIDTH: u16 = 64;
const EMPTY_MODEL_DIALOG_HEIGHT: u16 = 8;
const CONTENT_INSET_X: u16 = 2;
const MODEL_HEADER_LABEL: &str = "Select model";
const MODEL_HIGHLIGHT_SYMBOL: &str = DIALOG_SELECTION_SYMBOL;
const MODEL_ROWS: u16 = 11;

pub(super) fn render_model_overlay(
    model: &ModelOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let empty_selector = model.mode == ModelOverlayMode::Select && model.choices.is_empty();
    let inner = render_model_shell(area, model.mode, empty_selector, buf);
    if empty_selector {
        let (lines, selected) = model_lines(
            model,
            row_width(content_width(inner), MODEL_HIGHLIGHT_SYMBOL),
        );
        render_selectable_list(
            lines,
            selected,
            MODEL_HIGHLIGHT_SYMBOL,
            Rect::new(
                content_x(inner),
                inner.y.saturating_add(2),
                content_width(inner),
                2,
            ),
            Style::default().fg(text_color()).bg(modal_bg()),
            selected_row_style(),
            buf,
        );
        render_status(model, inner, 4, buf);
        render_footer(inner, buf);
        return;
    }

    render_field_label("Search", true, content_row(inner, 2), buf);
    render_editor(
        &model.filter,
        content_row(inner, 3),
        true,
        cursor_visible,
        Some("provider or model"),
        buf,
    );

    Paragraph::new(Span::styled(
        match model.mode {
            ModelOverlayMode::Select => "Models",
            ModelOverlayMode::Manage => "Manage models",
        },
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
    .render(content_row(inner, 5), buf);
    let model_area = Rect::new(
        content_x(inner),
        inner.y.saturating_add(6),
        content_width(inner),
        MODEL_ROWS,
    );
    let (lines, selected) = model_lines(model, row_width(model_area.width, MODEL_HIGHLIGHT_SYMBOL));
    render_selectable_list(
        lines,
        selected,
        MODEL_HIGHLIGHT_SYMBOL,
        model_area,
        Style::default().fg(text_color()).bg(modal_bg()),
        selected_row_style(),
        buf,
    );

    render_status(model, inner, 18, buf);
    render_footer(inner, buf);
}

fn render_model_shell(
    area: Rect,
    mode: ModelOverlayMode,
    empty_selector: bool,
    buf: &mut Buffer,
) -> Rect {
    let width = if empty_selector {
        EMPTY_MODEL_DIALOG_WIDTH
    } else {
        MODEL_DIALOG_WIDTH
    };
    let height = if empty_selector {
        EMPTY_MODEL_DIALOG_HEIGHT
    } else {
        MODEL_DIALOG_HEIGHT
    };
    let modal = centered_rect(area, width, height);
    let inner = render_modal_frame(modal, buf);
    let label = match mode {
        ModelOverlayMode::Select => MODEL_HEADER_LABEL,
        ModelOverlayMode::Manage => "Manage models",
    };
    render_dialog_header(label, content_row(inner, 0), buf);
    inner
}

fn render_status(model: &ModelOverlay, inner: Rect, row: u16, buf: &mut Buffer) {
    let (text, style) = if let Some(error) = model.errors.last() {
        (
            error.clone(),
            Style::default().fg(error_color()).bg(modal_bg()),
        )
    } else if let Some(message) = &model.message {
        (
            message.clone(),
            Style::default()
                .fg(accent_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD),
        )
    } else {
        (
            String::new(),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        )
    };
    Paragraph::new(Span::styled(text, style)).render(content_row(inner, row), buf);
}

fn render_footer(inner: Rect, buf: &mut Buffer) {
    Paragraph::new(Span::styled(
        "type filter | up/down choose | enter select | esc back",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(footer_row(inner), buf);
}

fn model_lines(model: &ModelOverlay, row_width: u16) -> (Vec<Line<'static>>, Option<usize>) {
    match model.mode {
        ModelOverlayMode::Select => selector_lines(model, row_width),
        ModelOverlayMode::Manage => manage_lines(model, row_width),
    }
}

fn selector_lines(model: &ModelOverlay, row_width: u16) -> (Vec<Line<'static>>, Option<usize>) {
    let mut lines = vec![text_line("+ Connect provider", row_width, text_color())];
    let mut selected = (model.selected == 0).then_some(0);
    let choices = model.visible_choices();
    if model.choices.is_empty() {
        lines.push(empty_list_line("No configured models", row_width));
    } else if choices.is_empty() {
        lines.push(empty_list_line("No visible models", row_width));
        selected = refresh_line(&mut lines, model, choices.len(), row_width).or(selected);
        selected = manage_line(&mut lines, model.selected, choices.len(), row_width).or(selected);
    } else {
        append_grouped_choice_lines(
            model,
            &choices,
            row_width,
            false,
            model.selected.checked_sub(1),
            &mut selected,
            &mut lines,
        );
        selected = refresh_line(&mut lines, model, choices.len(), row_width).or(selected);
        selected = manage_line(&mut lines, model.selected, choices.len(), row_width).or(selected);
    }
    (lines, selected)
}

fn refresh_line(
    lines: &mut Vec<Line<'static>>,
    model: &ModelOverlay,
    visible_choices: usize,
    row_width: u16,
) -> Option<usize> {
    let line_index = lines.len();
    let label = if model.refresh_request_id.is_some() {
        "↻ Refreshing provider models..."
    } else {
        "↻ Refresh provider models"
    };
    lines.push(text_line(label, row_width, text_color()));
    (model.selected == visible_choices.saturating_add(1)).then_some(line_index)
}

fn manage_line(
    lines: &mut Vec<Line<'static>>,
    selected: usize,
    visible_choices: usize,
    row_width: u16,
) -> Option<usize> {
    let line_index = lines.len();
    lines.push(text_line("Manage models", row_width, text_color()));
    (selected == visible_choices.saturating_add(2)).then_some(line_index)
}

fn manage_lines(model: &ModelOverlay, row_width: u16) -> (Vec<Line<'static>>, Option<usize>) {
    let choices = model.managed_choices();
    if choices.is_empty() {
        return (vec![empty_list_line("No models found", row_width)], None);
    }
    let mut lines = Vec::new();
    let mut selected = None;
    append_grouped_choice_lines(
        model,
        &choices,
        row_width,
        true,
        Some(model.selected),
        &mut selected,
        &mut lines,
    );
    (lines, selected)
}

fn append_grouped_choice_lines(
    model: &ModelOverlay,
    choices: &[ModelChoice],
    row_width: u16,
    show_visibility: bool,
    selected_choice: Option<usize>,
    selected_line: &mut Option<usize>,
    lines: &mut Vec<Line<'static>>,
) {
    let mut last_provider = None::<&str>;
    for (choice_index, choice) in choices.iter().enumerate() {
        if last_provider != Some(choice.provider_id.as_str()) {
            lines.push(text_line(&choice.provider_name, row_width, subtle_color()));
            last_provider = Some(choice.provider_id.as_str());
        }
        let line_index = lines.len();
        lines.push(choice_line(model, choice, row_width, show_visibility));
        if selected_choice == Some(choice_index) {
            *selected_line = Some(line_index);
        }
    }
}

fn choice_line(
    model: &ModelOverlay,
    choice: &ModelChoice,
    row_width: u16,
    show_visibility: bool,
) -> Line<'static> {
    let model_name = choice.model_name.as_deref().unwrap_or(&choice.model);
    let marker = if model.is_default(choice) {
        " default"
    } else if show_visibility && model.is_hidden(choice) {
        " hidden"
    } else {
        ""
    };
    text_line(&format!("  {model_name}{marker}"), row_width, text_color())
}

fn text_line(text: &str, row_width: u16, color: ratatui::style::Color) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(text.to_string(), row_width),
        Style::default().fg(color).bg(modal_bg()),
    ))
}

fn content_row(inner: Rect, row: u16) -> Rect {
    Rect::new(
        content_x(inner),
        inner.y.saturating_add(row),
        content_width(inner),
        1,
    )
}

fn footer_row(inner: Rect) -> Rect {
    Rect::new(
        content_x(inner),
        inner.bottom().saturating_sub(1),
        content_width(inner),
        1,
    )
}

fn content_x(inner: Rect) -> u16 {
    inner.x.saturating_add(CONTENT_INSET_X)
}

fn content_width(inner: Rect) -> u16 {
    inner.width.saturating_sub(CONTENT_INSET_X * 2)
}

fn row_width(row_width: u16, highlight_symbol: &str) -> u16 {
    row_width.saturating_sub(highlight_symbol.cell_width())
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::super::shell::test_support::buffer_text;
    use super::*;

    #[test]
    fn model_overlay_renders_exact_selector_geometry_and_focus() {
        let mut model = ModelOverlay::new(
            vec![crate::state::ModelChoice::new(
                "openrouter".to_string(),
                "OpenRouter".to_string(),
                "anthropic/claude-sonnet-4.5".to_string(),
            )],
            std::collections::HashMap::new(),
            None,
            None,
        );
        model.selected = 1;
        let area = Rect::new(0, 0, 100, 24);
        let mut buffer = Buffer::empty(area);
        render_model_overlay(&model, area, true, &mut buffer);

        let dialog = centered_rect(area, MODEL_DIALOG_WIDTH, MODEL_DIALOG_HEIGHT);
        let inner = Rect::new(
            dialog.x + 1,
            dialog.y + 1,
            dialog.width - 2,
            dialog.height - 2,
        );
        let expected_rows = [
            ("header", inner.y, "Select model".to_string()),
            ("search label", inner.y + 2, "Search".to_string()),
            ("model section", inner.y + 5, "Models".to_string()),
            (
                "connect action",
                inner.y + 6,
                "+ Connect provider".to_string(),
            ),
            ("provider group", inner.y + 7, "OpenRouter".to_string()),
            (
                "selected model",
                inner.y + 8,
                format!("{MODEL_HIGHLIGHT_SYMBOL}  anthropic/claude-sonnet-4.5"),
            ),
            (
                "refresh action",
                inner.y + 9,
                "↻ Refresh provider models".to_string(),
            ),
            ("manage action", inner.y + 10, "Manage models".to_string()),
        ];
        for (case, row, expected) in expected_rows {
            let text = (inner.left()..inner.right())
                .map(|x| buffer[(x, row)].symbol())
                .collect::<String>();
            let semantic = text.trim_end_matches([' ', '╱']).trim();
            assert_eq!(semantic, expected, "{case}: row {row}");
        }
        let selected_row = inner.y + 8;
        assert_eq!(
            buffer[(content_x(inner), selected_row)].symbol(),
            MODEL_HIGHLIGHT_SYMBOL.trim_end(),
            "focus marker coordinate"
        );
        let marker = &buffer[(content_x(inner), selected_row)];
        let selected_style = selected_row_style();
        assert_eq!(
            marker.fg,
            selected_style.fg.unwrap(),
            "focus marker foreground role"
        );
        assert_eq!(
            marker.bg,
            selected_style.bg.unwrap(),
            "focus marker background role"
        );
        assert!(
            marker.modifier.contains(Modifier::BOLD),
            "focus marker emphasis"
        );
        assert_eq!(
            buffer[(dialog.x - 1, dialog.y)].symbol(),
            " ",
            "outside left bound remains untouched"
        );
        assert_eq!(
            buffer[(dialog.right(), dialog.y)].symbol(),
            " ",
            "outside right bound remains untouched"
        );
    }

    #[test]
    fn empty_model_overlay_is_compact_and_action_first() {
        let model = ModelOverlay::new(Vec::new(), std::collections::HashMap::new(), None, None);
        let area = Rect::new(0, 0, 100, 24);
        let mut buffer = Buffer::empty(area);

        render_model_overlay(&model, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("Select model"));
        assert!(text.contains("+ Connect provider"));
        assert!(text.contains("No configured models"));
        assert!(!text.contains("Search"));
        assert!(!text.contains("Manage models"));
    }
}
