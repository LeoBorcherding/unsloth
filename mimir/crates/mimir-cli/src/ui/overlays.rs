use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget},
};

use crate::{
    commands::CommandItem,
    llm::openai_compatible,
    state::{LoginField, LoginOverlay, LoginStage, Overlay, PromptEditor},
};

use super::{
    layout::{centered_rect, pad_to_width},
    theme::{
        ACCENT, APP_BG, ERROR, FIELD_BG, HIGHLIGHT_BG, MODAL_BG, MUTED_TEXT, SECONDARY,
        SUBTLE_TEXT, TEXT, cursor_style,
    },
};

pub(super) fn render_overlay(
    overlay: &Overlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match overlay {
        Overlay::None => {}
        Overlay::Commands(commands) => render_command_palette(commands, area, cursor_visible, buf),
        Overlay::Login(login) => render_login_overlay(login, area, cursor_visible, buf),
    }
}

fn render_command_palette(
    commands: &crate::commands::CommandPalette,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let modal = centered_rect(area, 62, 14);
    Clear.render(modal, buf);
    let block = modal_block(" Commands ");
    let inner = block.inner(modal);
    block.render(modal, buf);

    render_inline_editor(
        &commands.filter,
        Rect::new(inner.x + 1, inner.y + 1, inner.width.saturating_sub(2), 1),
        cursor_visible,
        buf,
    );

    let list_area = Rect::new(inner.x + 1, inner.y + 3, inner.width.saturating_sub(2), 5);
    let command_lines = command_lines(
        &commands.filtered_commands(),
        commands.selected,
        list_area.width,
    );
    Paragraph::new(command_lines)
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
        .render(list_area, buf);

    Paragraph::new(Span::styled(
        "↑/↓ choose · enter confirm · esc cancel",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(
        Rect::new(
            inner.x + 1,
            inner.bottom().saturating_sub(2),
            inner.width.saturating_sub(2),
            1,
        ),
        buf,
    );
}

fn render_login_overlay(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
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
    let block = modal_block(" Login · OpenAI Compatible ");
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
    let block = modal_block(" Login · OpenAI Compatible ");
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
    let block = modal_block(" Select Model · OpenAI Compatible ");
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

fn render_field_label(label: &'static str, active: bool, area: Rect, buf: &mut Buffer) {
    let style = if active {
        Style::default()
            .fg(ACCENT)
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(MUTED_TEXT).bg(MODAL_BG)
    };
    Paragraph::new(Span::styled(label, style)).render(area, buf);
}

fn render_inline_editor(editor: &PromptEditor, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let mut spans = vec![
        Span::styled("> ", Style::default().fg(ACCENT).bg(MODAL_BG)),
        Span::styled(editor.text(), Style::default().fg(TEXT).bg(MODAL_BG)),
    ];
    if cursor_visible {
        spans.push(Span::styled(" ", cursor_style()));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::default().bg(MODAL_BG))
        .render(area, buf);
}

fn render_editor(
    editor: &PromptEditor,
    area: Rect,
    active: bool,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    buf.set_style(area, Style::default().fg(TEXT).bg(FIELD_BG));
    Paragraph::new(Span::styled(">", Style::default().fg(ACCENT).bg(FIELD_BG)))
        .render(Rect::new(area.x.saturating_add(1), area.y, 2, 1), buf);
    let input_area = Rect::new(
        area.x.saturating_add(3),
        area.y,
        area.width.saturating_sub(4),
        1,
    );
    if editor.is_empty() {
        render_empty_editor(input_area, active && cursor_visible, placeholder, buf);
        return;
    }

    let mut textarea = editor.textarea().clone();
    textarea.set_style(Style::default().fg(TEXT).bg(FIELD_BG));
    if !active || !cursor_visible {
        textarea.set_cursor_style(Style::default().fg(TEXT).bg(FIELD_BG));
    }
    (&textarea).render(input_area, buf);
}

fn render_empty_editor(
    area: Rect,
    cursor_visible: bool,
    placeholder: Option<&str>,
    buf: &mut Buffer,
) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    if let Some(placeholder) = placeholder {
        Paragraph::new(Span::styled(
            placeholder.to_string(),
            Style::default().fg(SUBTLE_TEXT).bg(FIELD_BG),
        ))
        .render(
            Rect::new(
                area.x.saturating_add(1),
                area.y,
                area.width.saturating_sub(1),
                1,
            ),
            buf,
        );
    }
}

fn command_lines(commands: &[CommandItem], selected: usize, row_width: u16) -> Vec<Line<'static>> {
    if commands.is_empty() {
        return vec![Line::from(Span::styled(
            pad_to_width("No commands found".to_string(), row_width),
            Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
        ))];
    }

    commands
        .iter()
        .enumerate()
        .map(|(index, command)| {
            let style = if index == selected {
                Style::default()
                    .fg(APP_BG)
                    .bg(HIGHLIGHT_BG)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(TEXT).bg(MODAL_BG)
            };
            Line::from(Span::styled(
                pad_to_width(
                    format!("{:<18} {}", command.name, command.description),
                    row_width,
                ),
                style,
            ))
        })
        .collect()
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

fn modal_block(title: &'static str) -> Block<'static> {
    Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACCENT).bg(MODAL_BG))
        .title_style(
            Style::default()
                .fg(SECONDARY)
                .bg(MODAL_BG)
                .add_modifier(Modifier::BOLD),
        )
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
}

#[cfg(test)]
mod tests {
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

    fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
    }
}
