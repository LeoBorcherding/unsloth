use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::ModelOverlay;

use super::super::theme::{ACCENT, MODAL_BG, SUBTLE_TEXT, TEXT};
use super::shell::{
    DialogLayout, MODEL_HEADER_RUNES, dialog_layout, justify_between, render_dialog_header,
    render_modal_frame, render_selectable_list, selected_row_style,
};

const MODEL_DIALOG_WIDTH: u16 = 72;
const MODEL_DIALOG_HEIGHT: u16 = 10;
const MODEL_VISIBLE_ROWS: u16 = 1;
const MODEL_HEADER_LABEL: &str = "Model";
const MODEL_HIGHLIGHT_SYMBOL: &str = "→ ";

pub(super) fn render_model_overlay(model: &ModelOverlay, area: Rect, buf: &mut Buffer) {
    let layout = model_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(MODEL_HEADER_LABEL, MODEL_HEADER_RUNES, layout.header, buf);

    render_selectable_list(
        setting_lines(model, row_width(layout.list.width, MODEL_HIGHLIGHT_SYMBOL)),
        Some(model.selected),
        MODEL_HIGHLIGHT_SYMBOL,
        layout.list,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    Paragraph::new(Span::styled(
        "Compaction",
        Style::default()
            .fg(ACCENT)
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD),
    ))
    .render(layout.input, buf);

    Paragraph::new(Span::styled(
        "←/→ adjust · enter apply · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(layout.footer, buf);
}

fn model_dialog_layout(area: Rect) -> DialogLayout {
    let mut layout = dialog_layout(
        area,
        MODEL_DIALOG_WIDTH,
        MODEL_DIALOG_HEIGHT,
        MODEL_VISIBLE_ROWS,
    );
    layout.list = Rect::new(
        layout.list.x,
        layout.input.y.saturating_add(2),
        layout.list.width,
        1,
    );
    layout
}

fn setting_lines(model: &ModelOverlay, row_width: u16) -> Vec<Line<'static>> {
    vec![setting_line(
        "Context window",
        &context_window_value(model),
        row_width,
    )]
}

fn setting_line(label: &str, value: &str, row_width: u16) -> Line<'static> {
    Line::from(Span::styled(
        justify_between(label, value, row_width),
        Style::default().fg(TEXT).bg(MODAL_BG),
    ))
}

fn context_window_value(model: &ModelOverlay) -> String {
    match model.settings.context_window_tokens {
        Some(tokens) => format!("← {} tokens →", comma_count(tokens)),
        None => "← Auto →".to_string(),
    }
}

fn comma_count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().rev().enumerate() {
        if index > 0 && index % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn row_width(row_width: u16, highlight_symbol: &str) -> u16 {
    row_width.saturating_sub(highlight_symbol.cell_width())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
    }

    #[test]
    fn model_overlay_renders_context_window_stepper() {
        let mut model = ModelOverlay::new(crate::session::ModelSettings::default());
        model.settings.context_window_tokens = Some(200_000);
        let area = Rect::new(0, 0, 90, 20);
        let mut buffer = Buffer::empty(area);

        render_model_overlay(&model, area, &mut buffer);

        let text = rendered_text(&buffer);
        assert!(text.contains("Model"));
        assert!(text.contains("Context window"));
        assert!(text.contains("← 200,000 tokens →"));
        assert!(text.contains("←/→ adjust"));
    }

    #[test]
    fn auto_context_window_uses_auto_label() {
        let model = ModelOverlay::new(crate::session::ModelSettings::default());

        assert_eq!(context_window_value(&model), "← Auto →");
    }
}
