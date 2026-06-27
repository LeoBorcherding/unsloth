use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::SettingsOverlay;

use super::super::{
    layout::centered_rect,
    theme::{ACCENT, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    COMMAND_HEADER_RUNES, justify_between, render_dialog_header, render_modal_frame,
    render_selectable_list, selected_row_style,
};

const SETTINGS_DIALOG_WIDTH: u16 = 48;
const SETTINGS_DIALOG_HEIGHT: u16 = 9;

pub(super) fn render_settings_overlay(settings: &SettingsOverlay, area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, SETTINGS_DIALOG_WIDTH, SETTINGS_DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buf);
    let content_x = inner.x.saturating_add(2);
    let content_width = inner.width.saturating_sub(4);

    render_dialog_header(
        "Settings",
        COMMAND_HEADER_RUNES,
        Rect::new(content_x, inner.y, content_width, 1),
        buf,
    );

    Paragraph::new(Span::styled(
        "Runtime",
        Style::default()
            .fg(ACCENT)
            .bg(MODAL_BG)
            .add_modifier(Modifier::BOLD),
    ))
    .render(
        Rect::new(content_x, inner.y.saturating_add(2), content_width, 1),
        buf,
    );

    let rows = vec![
        setting_row(
            "Effort",
            &format!("< {} >", settings.model.thinking_effort.as_str()),
            content_width,
        ),
        setting_row(
            "Context",
            &format!("< {} >", settings.model.context_window_label()),
            content_width,
        ),
    ];
    render_selectable_list(
        rows,
        Some(settings.selected),
        "",
        Rect::new(content_x, inner.y.saturating_add(3), content_width, 2),
        Style::default().fg(TEXT).bg(MODAL_BG),
        selected_row_style(),
        buf,
    );

    Paragraph::new(Span::styled(
        "left/right adjust | esc back",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(
        Rect::new(
            content_x,
            inner.bottom().saturating_sub(1),
            content_width,
            1,
        ),
        buf,
    );
}

fn setting_row(label: &'static str, value: &str, width: u16) -> Line<'static> {
    Line::from(Span::styled(
        justify_between(label, value, width),
        Style::default().fg(TEXT).bg(MODAL_BG),
    ))
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::Cell;

    use crate::{
        session::{ModelSettings, ThinkingEffort},
        state::SettingsOverlay,
    };

    use super::*;

    #[test]
    fn renders_effort_selector() {
        let area = Rect::new(0, 0, 64, 16);
        let mut buffer = Buffer::empty(area);
        let settings = SettingsOverlay::new(ModelSettings {
            context_window_tokens: Some(128_000),
            thinking_effort: ThinkingEffort::Max,
            ..ModelSettings::default()
        });

        render_settings_overlay(&settings, area, &mut buffer);

        let rendered = buffer.content.iter().map(Cell::symbol).collect::<String>();
        assert!(rendered.contains("Settings"));
        assert!(rendered.contains("Effort"));
        assert!(rendered.contains("< xhigh >"));
        assert!(rendered.contains("Context"));
        assert!(rendered.contains("< auto (128k) >"));
        assert!(!rendered.contains("->"));
    }
}
