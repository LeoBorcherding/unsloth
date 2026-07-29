use ratatui::{
    buffer::Buffer,
    layout::{Alignment, Rect},
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    llm::connection::ConnectionDraft,
    state::{LoginField, LoginOverlay, LoginStage, OAuthLoginMethod},
};

use super::super::{
    layout::{centered_rect, pad_to_width},
    theme::{error_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    empty_list_line, justify_between, render_dialog_header, render_editor, render_field_label,
    render_inline_editor, render_modal_frame, render_selectable_list, selected_row_style,
};

const LOGIN_DIALOG_WIDTH: u16 = 64;
const LOGIN_CREDENTIALS_HEIGHT: u16 = 15;
const LOGIN_VALIDATING_HEIGHT: u16 = 9;

const LOGIN_OAUTH_HEIGHT: u16 = 12;
const PROVIDER_PICKER_HEIGHT: u16 = 18;
const MODEL_PICKER_HEIGHT: u16 = 15;
const LOGIN_HEADER_LABEL: &str = "Connect provider";
const CUSTOM_HEADER_LABEL: &str = "Custom provider";
const MODEL_HEADER_LABEL: &str = "Select model";
const CONTENT_INSET_X: u16 = 2;
const PROVIDER_FILTER_ROW: u16 = 2;
const PROVIDER_LIST_ROW: u16 = 4;
const PROVIDER_VISIBLE_ROWS: u16 = 9;
const NAME_LABEL_ROW: u16 = 2;
const NAME_EDITOR_ROW: u16 = 3;
const BASE_URL_LABEL_ROW: u16 = 5;
const BASE_URL_EDITOR_ROW: u16 = 6;
const API_KEY_LABEL_ROW: u16 = 8;
const API_KEY_EDITOR_ROW: u16 = 9;
const ERROR_ROW: u16 = 11;
const VALIDATING_ROW: u16 = 3;
const MODEL_FILTER_ROW: u16 = 2;
const MODEL_LIST_ROW: u16 = 4;
const MODEL_VISIBLE_ROWS: u16 = 7;
const OPENAI_CHAT_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

pub(super) fn render_login_overlay(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    match login.stage {
        LoginStage::ProviderList => {
            render_provider_picker(login, area, cursor_visible, buf);
        }
        LoginStage::ProviderApiKey => render_provider_api_key(login, area, cursor_visible, buf),
        LoginStage::CustomCredentials => {
            render_custom_credentials(login, area, cursor_visible, buf);
        }
        LoginStage::Validating => render_login_validating(login, area, buf),

        LoginStage::OAuthMethod => render_oauth_method_picker(login, area, buf),
        LoginStage::OAuthBrowserCode => render_oauth_browser_code(login, area, cursor_visible, buf),

        LoginStage::OAuthDeviceCode => render_oauth_device_code(login, area, buf),
        LoginStage::ModelPicker => render_model_picker(login, area, cursor_visible, buf),
    }
}

fn render_provider_picker(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        PROVIDER_PICKER_HEIGHT,
        LOGIN_HEADER_LABEL,
        buf,
    );
    render_inline_editor(
        &login.provider_filter,
        content_row(inner, PROVIDER_FILTER_ROW),
        cursor_visible,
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
        (login.provider_choice_count() > 0).then_some(login.selected_provider),
        "",
        provider_area,
        Style::default().fg(text_color()).bg(modal_bg()),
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
        buf,
    );
    let provider_name = login
        .selected_provider_entry()
        .map_or("Provider", |entry| entry.name.as_str());
    Paragraph::new(Span::styled(
        format!("{provider_name} API Key"),
        Style::default().fg(text_color()).bg(modal_bg()),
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
    render_footer("enter save · esc providers", inner, buf);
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
        CUSTOM_HEADER_LABEL,
        buf,
    );

    render_field_label(
        "Name",
        login.active_field == LoginField::Name,
        content_row(inner, NAME_LABEL_ROW),
        buf,
    );
    render_editor(
        &login.name,
        content_row(inner, NAME_EDITOR_ROW),
        login.active_field == LoginField::Name,
        cursor_visible,
        Some("provider name"),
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
        Some(OPENAI_CHAT_DEFAULT_BASE_URL),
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
    render_footer("tab next field · enter save · esc back", inner, buf);
}

fn render_login_validating(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_VALIDATING_HEIGHT,
        LOGIN_HEADER_LABEL,
        buf,
    );
    Paragraph::new(Span::styled(
        format!("Fetching models from {}...", validating_label(login)),
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
    .alignment(Alignment::Center)
    .render(content_row(inner, VALIDATING_ROW), buf);
}

fn render_oauth_method_picker(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_VALIDATING_HEIGHT,
        LOGIN_HEADER_LABEL,
        buf,
    );
    Paragraph::new(Span::styled(
        "Choose ChatGPT login method",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 2), buf);
    let lines = [OAuthLoginMethod::BrowserCode, OAuthLoginMethod::DeviceCode]
        .into_iter()
        .map(|method| {
            let marker = if method == login.oauth_method {
                ">"
            } else {
                " "
            };
            Line::from(Span::styled(
                format!("{marker} {}", method.label()),
                Style::default().fg(text_color()).bg(modal_bg()),
            ))
        })
        .collect::<Vec<_>>();
    Paragraph::new(lines).render(
        Rect::new(
            inner.x + CONTENT_INSET_X,
            inner.y + 4,
            inner.width.saturating_sub(CONTENT_INSET_X * 2),
            2,
        ),
        buf,
    );
    render_error(login, inner, 7, buf);
    render_footer("↑/↓ choose · enter start · esc providers", inner, buf);
}

fn render_oauth_browser_code(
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
        buf,
    );
    Paragraph::new(Span::styled(
        "A browser window should open. If not, use this URL:",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 2), buf);
    let url = login
        .oauth_authorization_url
        .as_deref()
        .unwrap_or("Starting browser login...");
    Paragraph::new(Span::styled(
        url,
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 3), buf);
    Paragraph::new(Span::styled(
        "Paste callback URL or code:",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 6), buf);
    render_editor(
        &login.api_key,
        content_row(inner, 7),
        true,
        cursor_visible,
        Some("callback URL or code"),
        buf,
    );
    render_error(login, inner, 10, buf);
    render_footer("enter exchange · esc methods", inner, buf);
}

fn render_oauth_device_code(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        LOGIN_OAUTH_HEIGHT,
        LOGIN_HEADER_LABEL,
        buf,
    );
    let (url, code) = login
        .oauth_device_code
        .as_ref()
        .map_or(("Requesting login code...", ""), |info| {
            (info.verification_uri.as_str(), info.user_code.as_str())
        });
    Paragraph::new(Span::styled(
        "Open this URL in your browser:",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 2), buf);
    Paragraph::new(Span::styled(
        url,
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 3), buf);
    Paragraph::new(Span::styled(
        "Enter this code:",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(content_row(inner, 5), buf);
    Paragraph::new(Span::styled(
        code,
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
    .alignment(Alignment::Center)
    .render(content_row(inner, 6), buf);
    Paragraph::new(Span::styled(
        "Waiting for ChatGPT approval...",
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .alignment(Alignment::Center)
    .render(content_row(inner, 8), buf);
    render_footer("esc providers", inner, buf);
}

fn render_model_picker(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let inner = render_modal_shell(
        area,
        LOGIN_DIALOG_WIDTH,
        MODEL_PICKER_HEIGHT,
        MODEL_HEADER_LABEL,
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
        Style::default().fg(text_color()).bg(modal_bg()),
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
    buf: &mut Buffer,
) -> Rect {
    let modal = centered_rect(area, width, height);
    let inner = render_modal_frame(modal, buf);
    render_dialog_header(label, content_row(inner, 0), buf);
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
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
    .render(footer_row(inner), buf);
}

fn render_error(login: &LoginOverlay, inner: Rect, row: u16, buf: &mut Buffer) {
    if let Some(error) = &login.error {
        Paragraph::new(Span::styled(
            error.clone(),
            Style::default().fg(error_color()).bg(modal_bg()),
        ))
        .render(content_row(inner, row), buf);
    }
}

fn provider_lines(login: &LoginOverlay, row_width: u16) -> Vec<Line<'static>> {
    let mut lines = login
        .filtered_providers()
        .into_iter()
        .map(|entry| {
            let row = justify_between(
                entry.name.as_str(),
                login.provider_status_label(entry),
                row_width,
            );
            Line::from(Span::styled(
                row,
                Style::default().fg(text_color()).bg(modal_bg()),
            ))
        })
        .collect::<Vec<_>>();
    if login.custom_provider_is_visible() {
        lines.push(Line::from(Span::styled(
            pad_to_width("+ Custom provider".to_string(), row_width),
            Style::default().fg(text_color()).bg(modal_bg()),
        )));
    }

    if lines.is_empty() {
        lines.push(empty_list_line("No providers found", row_width));
    }
    lines
}

fn provider_footer(login: &LoginOverlay) -> String {
    let total = login.provider_choice_count();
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
                Style::default().fg(text_color()).bg(modal_bg()),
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
    use std::collections::HashMap;

    use cersei_provider::registry::ProviderRegistry;

    use super::super::shell::test_support::{buffer_row, buffer_text};
    use super::*;

    #[test]
    fn provider_rows_render_configuration_statuses_and_count() {
        let registry = ProviderRegistry::builtin();
        let providers = ["openrouter", "ollama"]
            .into_iter()
            .map(|id| {
                registry
                    .provider(id)
                    .expect("test provider should exist")
                    .clone()
            })
            .collect::<Vec<_>>();
        let mut login =
            LoginOverlay::with_provider_credentials_and_providers(1, HashMap::new(), providers);
        login.remember_provider_api_key("openrouter".to_string(), "key".to_string());
        login.open_provider_list();
        login.selected_provider = login
            .providers()
            .iter()
            .position(|entry| entry.id == "openrouter")
            .unwrap();
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_provider_picker(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains("OpenRouter"));
        assert!(text.contains("configured"));
        assert!(text.contains("Ollama"));
        assert!(
            text.contains("checking") || text.contains("reachable") || text.contains("unreachable")
        );
        assert!(text.contains('/'));
    }

    #[test]
    fn custom_credentials_render_visible_optional_api_key() {
        let mut login = LoginOverlay::new(1);
        login.open_custom_connection();
        login.name.insert_str("Local");
        login.api_key.insert_str("sk-visible-test");
        login.active_field = LoginField::ApiKey;
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_custom_credentials(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains(CUSTOM_HEADER_LABEL));
        assert!(text.contains('╱'));
        assert!(text.contains("Name"));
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
        assert!(text.contains("Name"));
        assert!(text.contains(OPENAI_CHAT_DEFAULT_BASE_URL));
    }

    #[test]
    fn login_modal_row_geometry_style_matrix() {
        let login = LoginOverlay::new(1);
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);
        render_provider_picker(&login, area, true, &mut buffer);
        let modal = centered_rect(area, LOGIN_DIALOG_WIDTH, PROVIDER_PICKER_HEIGHT);
        for (case, row, expected_label) in [
            ("modal border excludes header", modal.y, false),
            ("header is inside modal", modal.y + 1, true),
        ] {
            let text = buffer_row(&buffer, area, row);
            assert_eq!(text.contains(LOGIN_HEADER_LABEL), expected_label, "{case}");
        }

        let rows = model_lines(&login, &["a"], 12);
        assert_eq!(rows.len(), 1, "single model row");
        assert_eq!(rows[0].width(), 12, "selectable row fills available width");
        assert_eq!(
            rows[0].spans[0].style.bg,
            Some(modal_bg()),
            "selectable row modal background"
        );
    }

    #[test]
    fn model_picker_uses_diagonal_header_and_openrouter_display() {
        let mut login = LoginOverlay::new(1);
        let provider = login
            .providers()
            .iter()
            .find(|entry| entry.id == "openrouter")
            .expect("openrouter provider should exist")
            .clone();
        let mut auth = cersei_provider::registry::AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        login.begin_validating(2, ConnectionDraft::new(provider, auth));
        login.show_models(vec!["anthropic/claude-sonnet-4.5".to_string()]);
        let area = Rect::new(0, 0, 90, 24);
        let mut buffer = Buffer::empty(area);

        render_model_picker(&login, area, true, &mut buffer);

        let text = buffer_text(&buffer);
        assert!(text.contains(MODEL_HEADER_LABEL));
        assert!(text.contains('╱'));
        assert!(text.contains("openrouter/anthropic/claude-sonnet-4.5"));
        assert!(!text.contains("Select Model"));
    }
}
