use ratatui::style::{Color, Modifier, Style};

pub(super) const BACKGROUND: Color = Color::Rgb(0x22, 0x21, 0x2C);
pub(super) const FOREGROUND: Color = Color::Rgb(0xF8, 0xF8, 0xF2);
pub(super) const COMMENT: Color = Color::Rgb(0x79, 0x70, 0xA9);
pub(super) const SELECTION: Color = Color::Rgb(0x45, 0x41, 0x58);
pub(super) const CYAN: Color = Color::Rgb(0x80, 0xFF, 0xEA);
pub(super) const GREEN: Color = Color::Rgb(0x8A, 0xFF, 0x80);
pub(super) const ORANGE: Color = Color::Rgb(0xFF, 0xCA, 0x80);
pub(super) const PINK: Color = Color::Rgb(0xFF, 0x80, 0xBF);
pub(super) const PURPLE: Color = Color::Rgb(0x95, 0x80, 0xFF);
pub(super) const RED: Color = Color::Rgb(0xFF, 0x95, 0x80);
pub(super) const YELLOW: Color = Color::Rgb(0xFF, 0xFF, 0x80);
pub(super) const BRIGHT_BLACK: Color = Color::Rgb(0x50, 0x4C, 0x67);

pub(super) const APP_BG: Color = BACKGROUND;
pub(super) const TEXT: Color = FOREGROUND;
pub(super) const MUTED_TEXT: Color = COMMENT;
pub(super) const SUBTLE_TEXT: Color = COMMENT;
pub(super) const ACCENT: Color = YELLOW;
pub(super) const ERROR: Color = RED;
pub(super) const MODAL_BG: Color = BACKGROUND;
pub(super) const HIGHLIGHT_BG: Color = SELECTION;

pub(super) fn surface_style() -> Style {
    Style::default().fg(TEXT).bg(APP_BG)
}

pub(super) fn prompt_style() -> Style {
    surface_style()
}

pub(super) fn prompt_marker_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(super) fn user_marker_style() -> Style {
    Style::default().fg(GREEN).add_modifier(Modifier::BOLD)
}

pub(super) fn assistant_marker_style() -> Style {
    Style::default().fg(PURPLE).add_modifier(Modifier::BOLD)
}

pub(super) fn system_marker_style() -> Style {
    Style::default().fg(ORANGE).add_modifier(Modifier::BOLD)
}

pub(super) fn muted_style() -> Style {
    Style::default().fg(MUTED_TEXT)
}

pub(super) fn body_style() -> Style {
    Style::default().fg(TEXT)
}

pub(super) fn thinking_header_style() -> Style {
    Style::default().fg(PURPLE).add_modifier(Modifier::BOLD)
}

pub(super) fn thinking_body_style() -> Style {
    Style::default().fg(COMMENT).add_modifier(Modifier::ITALIC)
}

pub(super) fn block_border_style() -> Style {
    Style::default().fg(BRIGHT_BLACK)
}

pub(super) fn running_style() -> Style {
    Style::default().fg(YELLOW).add_modifier(Modifier::BOLD)
}

pub(super) fn error_style() -> Style {
    Style::default().fg(RED).add_modifier(Modifier::BOLD)
}

pub(super) fn heading_style(level: u8) -> Style {
    match level {
        1 => Style::default().fg(PINK).add_modifier(Modifier::BOLD),
        2 => Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
        _ => Style::default()
            .fg(PURPLE)
            .add_modifier(Modifier::BOLD | Modifier::ITALIC),
    }
}

pub(super) fn inline_code_style() -> Style {
    Style::default().fg(ORANGE)
}

pub(super) fn list_marker_style() -> Style {
    Style::default().fg(CYAN).add_modifier(Modifier::BOLD)
}

pub(super) fn blockquote_style() -> Style {
    Style::default().fg(COMMENT).add_modifier(Modifier::ITALIC)
}

pub(super) fn code_block_border_style() -> Style {
    Style::default().fg(COMMENT)
}

pub(super) fn tool_name_style() -> Style {
    Style::default().fg(CYAN).add_modifier(Modifier::BOLD)
}

pub(super) fn cursor_style() -> Style {
    Style::default()
        .fg(BACKGROUND)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dracula_pro_tokens_use_expected_rgb_values() {
        assert_eq!(BACKGROUND, Color::Rgb(0x22, 0x21, 0x2C));
        assert_eq!(FOREGROUND, Color::Rgb(0xF8, 0xF8, 0xF2));
        assert_eq!(COMMENT, Color::Rgb(0x79, 0x70, 0xA9));
        assert_eq!(SELECTION, Color::Rgb(0x45, 0x41, 0x58));
        assert_eq!(CYAN, Color::Rgb(0x80, 0xFF, 0xEA));
        assert_eq!(GREEN, Color::Rgb(0x8A, 0xFF, 0x80));
        assert_eq!(ORANGE, Color::Rgb(0xFF, 0xCA, 0x80));
        assert_eq!(PINK, Color::Rgb(0xFF, 0x80, 0xBF));
        assert_eq!(PURPLE, Color::Rgb(0x95, 0x80, 0xFF));
        assert_eq!(RED, Color::Rgb(0xFF, 0x95, 0x80));
        assert_eq!(YELLOW, Color::Rgb(0xFF, 0xFF, 0x80));
        assert_eq!(BRIGHT_BLACK, Color::Rgb(0x50, 0x4C, 0x67));
    }

    #[test]
    fn role_styles_map_to_dracula_semantics() {
        assert_eq!(prompt_style().fg, Some(FOREGROUND));
        assert_eq!(prompt_style().bg, Some(BACKGROUND));
        assert_eq!(prompt_marker_style().fg, Some(YELLOW));
        assert_eq!(user_marker_style().fg, Some(GREEN));
        assert_eq!(assistant_marker_style().fg, Some(PURPLE));
        assert_eq!(system_marker_style().fg, Some(ORANGE));
        assert_eq!(tool_name_style().fg, Some(CYAN));
        assert!(user_marker_style().add_modifier.contains(Modifier::BOLD));
    }
}
