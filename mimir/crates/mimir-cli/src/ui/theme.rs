use ratatui::style::{Color, Modifier, Style};

pub(super) const APP_BG: Color = Color::Rgb(10, 10, 10);
pub(super) const SURFACE_BG: Color = Color::Rgb(10, 10, 10);
pub(super) const PROMPT_BG: Color = Color::Rgb(20, 20, 20);
pub(super) const TEXT: Color = Color::Rgb(238, 238, 238);
pub(super) const MUTED_TEXT: Color = Color::Rgb(128, 128, 128);
pub(super) const SUBTLE_TEXT: Color = Color::Rgb(96, 96, 96);
pub(super) const ACCENT: Color = Color::Rgb(201, 162, 77);
pub(super) const SECONDARY: Color = Color::Rgb(139, 107, 43);
pub(super) const INFO: Color = Color::Rgb(86, 182, 194);
pub(super) const ERROR: Color = Color::Rgb(224, 108, 117);
pub(super) const WARNING: Color = Color::Rgb(196, 126, 42);
pub(super) const SUCCESS: Color = Color::Rgb(127, 216, 143);
pub(super) const MODAL_BG: Color = Color::Rgb(10, 10, 10);
pub(super) const FIELD_BG: Color = Color::Rgb(30, 30, 30);
pub(super) const HIGHLIGHT_BG: Color = Color::Rgb(201, 162, 77);

pub(super) fn prompt_style() -> Style {
    Style::default().fg(TEXT).bg(PROMPT_BG)
}

pub(super) fn prompt_marker_style() -> Style {
    Style::default()
        .fg(ACCENT)
        .bg(PROMPT_BG)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn cursor_style() -> Style {
    Style::default()
        .fg(Color::Black)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}
