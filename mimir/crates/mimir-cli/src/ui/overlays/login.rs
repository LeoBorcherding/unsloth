use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};

use crate::{
    llm::openai_compatible,
    state::{LoginField, LoginOverlay, LoginStage},
};

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{APP_BG, ERROR, HIGHLIGHT_BG, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{render_editor, render_field_label, render_inline_editor, titled_modal_block};

pub(super) fn render_login_overlay(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match login.stage {
        LoginStage::Credentials => render_login_credentials(login, area, cursor_visible, buf),
        LoginStage::Validating => render_login_validating(area, buf),
        LoginStage::ModelPicker => render_model_picker(login, area, cursor_visible, buf),
    }
}

fn render_login_credentials(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let modal = centered_rect(area, 58, 11);
    Clear.render(modal, buf);
    let block = titled_modal_block(" Login · OpenAI Compatible ");
    let inner = block.inner(modal);
    block.render(modal, buf);

    render_field_label(
        "Base URL",
        login.active_field == LoginField::BaseUrl,
        Rect::new(inner.x + 2, inner.y, inner.width.saturating_sub(4), 1),
        buf,
    );
    render_editor(
        &login.base_url,
        Rect::new(inner.x + 2, inner.y + 1, inner.width.saturating_sub(4), 1),
        login.active_field == LoginField::BaseUrl,
        cursor_visible,
        Some(openai_compatible::default_base_url()),
        buf,
    );

    render_field_label(
        "API Key",
        login.active_field == LoginField::ApiKey,
        Rect::new(inner.x + 2, inner.y + 3, inner.width.saturating_sub(4), 1),
        buf,
    );
    render_editor(
        &login.api_key,
        Rect::new(inner.x + 2, inner.y + 4, inner.width.saturating_sub(4), 1),
        login.active_field == LoginField::ApiKey,
        cursor_visible,
        None,
        buf,
    );

    if let Some(error) = &login.error {
        Paragraph::new(Span::styled(
            error.clone(),
            Style::default().fg(ERROR).bg(MODAL_BG),
        ))
        .render(
            Rect::new(inner.x + 2, inner.y + 6, inner.width.saturating_sub(4), 1),
            buf,
        );
    }

    Paragraph::new(Span::styled(
        "tab next field · enter validate · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(
        Rect::new(
            inner.x + 2,
            inner.bottom().saturating_sub(1),
            inner.width.saturating_sub(4),
            1,
        ),
        buf,
    );
}

fn render_login_validating(area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, 58, 9);
    Clear.render(modal, buf);
    let block = titled_modal_block(" Login · OpenAI Compatible ");
    let inner = block.inner(modal);
    block.render(modal, buf);
    Paragraph::new(Span::styled(
        "Validating credentials and fetching models...",
        Style::default().fg(TEXT).bg(MODAL_BG),
    ))
    .alignment(Alignment::Center)
    .render(
        Rect::new(inner.x + 1, inner.y + 3, inner.width.saturating_sub(2), 1),
        buf,
    );
}

fn render_model_picker(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let modal = centered_rect(area, 58, 15);
    Clear.render(modal, buf);
    let block = titled_modal_block(" Select Model · OpenAI Compatible ");
    let inner = block.inner(modal);
    block.render(modal, buf);

    render_inline_editor(
        &login.model_filter,
        Rect::new(inner.x + 2, inner.y + 1, inner.width.saturating_sub(4), 1),
        cursor_visible,
        buf,
    );

    let model_area = Rect::new(inner.x + 2, inner.y + 3, inner.width.saturating_sub(4), 7);
    Paragraph::new(model_lines(
        &login.filtered_models(),
        login.selected_model,
        model_area.width,
    ))
    .style(Style::default().fg(TEXT).bg(MODAL_BG))
    .render(model_area, buf);

    Paragraph::new(Span::styled(
        "↑/↓ choose · enter connect · esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(
        Rect::new(
            inner.x + 2,
            inner.bottom().saturating_sub(1),
            inner.width.saturating_sub(4),
            1,
        ),
        buf,
    );
}

fn model_lines(models: &[&str], selected: usize, row_width: u16) -> Vec<Line<'static>> {
    if models.is_empty() {
        return vec![Line::from(Span::styled(
            pad_to_width("No models found".to_string(), row_width),
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        ))];
    }

    let visible_rows = 7;
    let start = selected.saturating_sub(visible_rows - 1);
    models
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows)
        .map(|(index, model)| {
            let style = if index == selected {
                Style::default()
                    .fg(APP_BG)
                    .bg(HIGHLIGHT_BG)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(TEXT).bg(MODAL_BG)
            };
            Line::from(Span::styled(
                pad_to_width((*model).to_string(), row_width),
                style,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::super::shell::test_support::buffer_text;
    use super::*;

    #[test]
    fn login_credentials_render_visible_api_key() {
        let mut login = LoginOverlay::new(1);
        login.api_key.insert_str("sk-visible-test");
        login.active_field = LoginField::ApiKey;
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        render_login_credentials(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("Base URL"));
        assert!(text.contains("API Key"));
        assert!(text.contains("sk-visible-test"));
    }

    #[test]
    fn login_base_url_is_placeholder_only() {
        let login = LoginOverlay::new(1);
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        render_login_credentials(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(login.base_url.is_empty());
        assert!(text.contains(openai_compatible::default_base_url()));
    }

    #[test]
    fn selectable_rows_pad_to_available_width() {
        let rows = model_lines(&["a"], 0, 12);

        assert_eq!(rows[0].width(), 12);
    }
}
