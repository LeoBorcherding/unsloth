use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Rect},
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    llm::{connection::ConnectionDraft, openai_compatible},
    state::{LoginConnectionOption, LoginField, LoginOverlay, LoginStage},
};

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{ERROR, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    LOGIN_HEADER_RUNES, MODEL_HEADER_RUNES, empty_list_line, justify_between, render_dialog_header,
    render_editor, render_field_label, render_inline_editor, render_modal_frame,
    render_selectable_list, selected_row_style,
};

const LOGIN_DIALOG_WIDTH: u16 = 64;
const LOGIN_MENU_HEIGHT: u16 = 12;
const LOGIN_CREDENTIALS_HEIGHT: u16 = 13;
const LOGIN_VALIDATING_HEIGHT: u16 = 9;
const PROVIDER_PICKER_HEIGHT: u16 = 18;
const MODEL_PICKER_HEIGHT: u16 = 15;
const LOGIN_HEADER_LABEL: &str = "Login";
const MODEL_HEADER_LABEL: &str = "Models";
const CONTENT_INSET_X: u16 = 2;
const MENU_LIST_ROW: u16 = 2;
const MENU_VISIBLE_ROWS: u16 = 3;
const PROVIDER_LIST_ROW: u16 = 2;
const PROVIDER_VISIBLE_ROWS: u16 = 10;
const BASE_URL_LABEL_ROW: u16 = 2;
const BASE_URL_EDITOR_ROW: u16 = 3;
const API_KEY_LABEL_ROW: u16 = 5;
const API_KEY_EDITOR_ROW: u16 = 6;
const ERROR_ROW: u16 = 8;
const VALIDATING_ROW: u16 = 3;
const MODEL_FILTER_ROW: u16 = 2;
const MODEL_LIST_ROW: u16 = 4;
const MODEL_VISIBLE_ROWS: u16 = 7;

pub(super) fn render_login_overlay(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match login.stage {
        LoginStage::ConnectionMenu => render_connection_menu(login, area, buf),
        LoginStage::ProviderList => render_provider_picker(login, area, buf),
        LoginStage::ProviderApiKey => render_provider_api_key(login, area, cursor_visible, buf),
        LoginStage::CustomCredentials => {
            render_custom_credentials(login, area, cursor_visible, buf);
        }
        LoginStage::Validating => render_login_validating(login, area, buf),
        LoginStage::ModelPicker => render_model_picker(login, area, cursor_visible, buf),
    }
}

fn render_connection_menu(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_MENU_HEIGHT,
        LOGIN_HEADER_LABEL,
        LOGIN_HEADER_RUNES,
        buf,
    );
    let list_area = Rect::new(
        inner.x + CONTENT_INSET_X,
        inner.y + MENU_LIST_ROW,
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        MENU_VISIBLE_ROWS,
    );

    render_selectable_list(
        connection_lines(list_area.width),
        Some(login.selected_connection_option),
        "",
        list_area,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );
    render_error(login, inner, ERROR_ROW, buf);
    render_footer("↑/↓ choose · enter select · esc back", inner, buf);
}

fn render_provider_picker(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        PROVIDER_PICKER_HEIGHT,
        LOGIN_HEADER_LABEL,
        LOGIN_HEADER_RUNES,
        buf,
    );
    let provider_area = Rect::new(
        inner.x + CONTENT_INSET_X,
        inner.y + PROVIDER_LIST_ROW,
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        PROVIDER_VISIBLE_ROWS,
    );

    render_selectable_list(
        provider_lines(login, provider_area.width),
        Some(login.selected_provider),
        "",
        provider_area,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );
    render_error(
        login,
        inner,
        PROVIDER_LIST_ROW + PROVIDER_VISIBLE_ROWS + 1,
        buf,
    );
    render_footer(&provider_footer(login), inner, buf);
}

fn render_provider_api_key(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_CREDENTIALS_HEIGHT,
        LOGIN_HEADER_LABEL,
        LOGIN_HEADER_RUNES,
        buf,
    );
    let provider_name = login
        .selected_provider_entry()
        .map_or("Provider", |entry| entry.name);
    Paragraph::new(Span::styled(
        format!("{provider_name} API Key"),
        Style::default().fg(TEXT).bg(MODAL_BG),
    ))
    .render(content_row(inner, API_KEY_LABEL_ROW), buf);
    render_editor(
        &login.api_key,
        content_row(inner, API_KEY_EDITOR_ROW),
        true,
        cursor_visible,
        None,
        buf,
    );
    render_error(login, inner, ERROR_ROW, buf);
    render_footer("enter continue · esc providers", inner, buf);
}

fn render_custom_credentials(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_CREDENTIALS_HEIGHT,
        LOGIN_HEADER_LABEL,
        LOGIN_HEADER_RUNES,
        buf,
    );

    render_field_label(
        "Base URL",
        login.active_field == LoginField::BaseUrl,
        content_row(inner, BASE_URL_LABEL_ROW),
        buf,
    );
    render_editor(
        &login.base_url,
        content_row(inner, BASE_URL_EDITOR_ROW),
        login.active_field == LoginField::BaseUrl,
        cursor_visible,
        Some(openai_compatible::default_base_url()),
        buf,
    );

    render_field_label(
        "API Key",
        login.active_field == LoginField::ApiKey,
        content_row(inner, API_KEY_LABEL_ROW),
        buf,
    );
    render_editor(
        &login.api_key,
        content_row(inner, API_KEY_EDITOR_ROW),
        login.active_field == LoginField::ApiKey,
        cursor_visible,
        Some("optional"),
        buf,
    );

    render_error(login, inner, ERROR_ROW, buf);
    render_footer("tab next field · enter fetch models · esc back", inner, buf);
}

fn render_login_validating(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_VALIDATING_HEIGHT,
        LOGIN_HEADER_LABEL,
        LOGIN_HEADER_RUNES,
        buf,
    );
    Paragraph::new(Span::styled(
        format!("Fetching models from {}...", validating_label(login)),
        Style::default().fg(TEXT).bg(MODAL_BG),
    ))
    .alignment(Alignment::Center)
    .render(content_row(inner, VALIDATING_ROW), buf);
}

fn render_model_picker(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        MODEL_PICKER_HEIGHT,
        MODEL_HEADER_LABEL,
        MODEL_HEADER_RUNES,
        buf,
    );

    render_inline_editor(
        &login.model_filter,
        content_row(inner, MODEL_FILTER_ROW),
        cursor_visible,
        buf,
    );

    let model_area = Rect::new(
        inner.x + CONTENT_INSET_X,
        inner.y + MODEL_LIST_ROW,
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        MODEL_VISIBLE_ROWS,
    );
    let filtered_models = login.filtered_models();
    render_selectable_list(
        model_lines(login, &filtered_models, model_area.width),
        selected_model_index(filtered_models.len(), login.selected_model),
        "",
        model_area,
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    render_footer("↑/↓ choose · enter connect · esc back", inner, buf);
}

fn render_modal_shell(
    area: Rect,
    width: u16,
    height: u16,
    label: &'static str,
    runes: &'static [char],
    buf: &mut Buffer,
) -> Rect {
    let modal = centered_rect(area, width, height);
    let inner = render_modal_frame(modal, buf);
    render_dialog_header(label, runes, content_row(inner, 0), buf);
    inner
}

fn content_row(inner: Rect, row: u16) -> Rect {
    Rect::new(
        inner.x.saturating_add(CONTENT_INSET_X),
        inner.y.saturating_add(row),
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        1,
    )
}

fn footer_row(inner: Rect) -> Rect {
    Rect::new(
        inner.x.saturating_add(CONTENT_INSET_X),
        inner.bottom().saturating_sub(1),
        inner.width.saturating_sub(CONTENT_INSET_X * 2),
        1,
    )
}

fn render_footer(text: &str, inner: Rect, buf: &mut Buffer) {
    Paragraph::new(Span::styled(
        text.to_string(),
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(footer_row(inner), buf);
}

fn render_error(login: &LoginOverlay, inner: Rect, row: u16, buf: &mut Buffer) {
    if let Some(error) = &login.error {
        Paragraph::new(Span::styled(
            error.clone(),
            Style::default().fg(ERROR).bg(MODAL_BG),
        ))
        .render(content_row(inner, row), buf);
    }
}

fn connection_lines(row_width: u16) -> Vec<Line<'static>> {
    [
        (
            LoginConnectionOption::Subscription,
            "Use a subscription",
            "coming soon",
        ),
        (LoginConnectionOption::ApiKey, "Use an API key", ""),
        (LoginConnectionOption::Custom, "Use custom connection", ""),
    ]
    .into_iter()
    .map(|(_, label, status)| {
        let row = if status.is_empty() {
            pad_to_width(label.to_string(), row_width)
        } else {
            justify_between(label, status, row_width)
        };
        Line::from(Span::styled(row, Style::default().fg(TEXT).bg(MODAL_BG)))
    })
    .collect()
}

fn provider_lines(login: &LoginOverlay, row_width: u16) -> Vec<Line<'static>> {
    login
        .providers()
        .iter()
        .map(|entry| {
            let row = justify_between(entry.name, login.provider_status_label(entry), row_width);
            Line::from(Span::styled(row, Style::default().fg(TEXT).bg(MODAL_BG)))
        })
        .collect()
}

fn provider_footer(login: &LoginOverlay) -> String {
    let total = login.providers().len();
    let selected = if total == 0 {
        0
    } else {
        login.selected_provider.saturating_add(1)
    };
    format!("↑/↓ choose · enter select · esc back · {selected}/{total}")
}

fn model_lines(login: &LoginOverlay, models: &[&str], row_width: u16) -> Vec<Line<'static>> {
    if models.is_empty() {
        return vec![empty_list_line("No models found", row_width)];
    }

    models
        .iter()
        .map(|model| {
            Line::from(Span::styled(
                pad_to_width(login.model_display(model), row_width),
                Style::default().fg(TEXT).bg(MODAL_BG),
            ))
        })
        .collect()
}

fn validating_label(login: &LoginOverlay) -> String {
    login
        .pending_connection
        .as_ref()
        .map_or_else(|| "provider".to_string(), ConnectionDraft::status_label)
}

const fn selected_model_index(model_count: usize, selected: usize) -> Option<usize> {
    if model_count == 0 {
        None
    } else {
        Some(selected)
    }
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::super::shell::test_support::{buffer_row, buffer_text};
    use super::*;

    #[test]
    fn connection_menu_renders_all_first_screen_choices() {
        let login = LoginOverlay::new(1);
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_connection_menu(&login, area, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("Use a subscription"));
        assert!(text.contains("coming soon"));
        assert!(text.contains("Use an API key"));
        assert!(text.contains("Use custom connection"));
    }

    #[test]
    fn provider_rows_render_configuration_statuses_and_count() {
        let mut login = LoginOverlay::new(1);
        login.remember_provider_api_key("openrouter".to_string(), "key".to_string());
        login.open_provider_list();
        login.selected_provider = login
            .providers()
            .iter()
            .position(|entry| entry.id == "openrouter")
            .unwrap();
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_provider_picker(&login, area, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("OpenRouter"));
        assert!(text.contains("configured"));
        assert!(text.contains("Ollama"));
        assert!(text.contains("reachable") || text.contains("unreachable"));
        assert!(text.contains('/'));
    }

    #[test]
    fn custom_credentials_render_visible_optional_api_key() {
        let mut login = LoginOverlay::new(1);
        login.open_custom_connection();
        login.api_key.insert_str("sk-visible-test");
        login.active_field = LoginField::ApiKey;
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_custom_credentials(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains(LOGIN_HEADER_LABEL));
        assert!(text.contains(super::super::shell::LOGIN_HEADER_RUNES[0]));
        assert!(text.contains("Base URL"));
        assert!(text.contains("API Key"));
        assert!(text.contains("sk-visible-test"));
    }

    #[test]
    fn custom_base_url_is_placeholder_only() {
        let mut login = LoginOverlay::new(1);
        login.open_custom_connection();
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_custom_credentials(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(login.base_url.is_empty());
        assert!(text.contains(openai_compatible::default_base_url()));
    }

    #[test]
    fn login_header_renders_inside_modal() {
        let login = LoginOverlay::new(1);
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_connection_menu(&login, area, &mut buffer);

        let modal = centered_rect(area, LOGIN_DIALOG_WIDTH, LOGIN_MENU_HEIGHT);
        let top_row = buffer_row(&buffer, area, modal.y);
        let header_row = buffer_row(&buffer, area, modal.y + 1);
        assert!(!top_row.contains(LOGIN_HEADER_LABEL));
        assert!(header_row.contains(LOGIN_HEADER_LABEL));
    }

    #[test]
    fn model_picker_uses_own_header_pattern_and_openrouter_display() {
        let mut login = LoginOverlay::new(1);
        login.begin_validating(
            2,
            ConnectionDraft::Registry {
                provider_id: "openrouter".to_string(),
                auth: cersei::provider::router::RegistryAuth::ApiKey("key".to_string()),
            },
        );
        login.show_models(vec!["anthropic/claude-sonnet-4.5".to_string()]);
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_model_picker(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains(MODEL_HEADER_LABEL));
        assert!(text.contains(super::super::shell::MODEL_HEADER_RUNES[0]));
        assert!(text.contains("openrouter/anthropic/claude-sonnet-4.5"));
        assert!(!text.contains("Select Model"));
    }

    #[test]
    fn selectable_rows_pad_to_available_width() {
        let login = LoginOverlay::new(1);
        let rows = model_lines(&login, &["a"], 12);

        assert_eq!(rows[0].width(), 12);
    }
}
