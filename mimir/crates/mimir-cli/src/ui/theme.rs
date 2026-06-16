#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "full Dracula Pro palette tokens are kept for renderer-facing styles"
    )
)]

use ratatui::style::{Color, Modifier, Style};

pub(super) const BLACK: Color = Color::Rgb(0x22, 0x21, 0x2C);
pub(super) const RED: Color = Color::Rgb(0xFF, 0x95, 0x80);
pub(super) const GREEN: Color = Color::Rgb(0x8A, 0xFF, 0x80);
pub(super) const YELLOW: Color = Color::Rgb(0xFF, 0xFF, 0x80);
pub(super) const BLUE: Color = Color::Rgb(0x95, 0x80, 0xFF);
pub(super) const MAGENTA: Color = Color::Rgb(0xFF, 0x80, 0xBF);
pub(super) const CYAN: Color = Color::Rgb(0x80, 0xFF, 0xEA);
pub(super) const WHITE: Color = Color::Rgb(0xF8, 0xF8, 0xF2);

pub(super) const BRIGHT_BLACK: Color = Color::Rgb(0x50, 0x4C, 0x67);
pub(super) const BRIGHT_RED: Color = Color::Rgb(0xFF, 0xAA, 0x99);
pub(super) const BRIGHT_GREEN: Color = Color::Rgb(0xA2, 0xFF, 0x99);
pub(super) const BRIGHT_YELLOW: Color = Color::Rgb(0xFF, 0xFF, 0x99);
pub(super) const BRIGHT_BLUE: Color = Color::Rgb(0xAA, 0x99, 0xFF);
pub(super) const BRIGHT_MAGENTA: Color = Color::Rgb(0xFF, 0x99, 0xCC);
pub(super) const BRIGHT_CYAN: Color = Color::Rgb(0x99, 0xFF, 0xEE);
pub(super) const BRIGHT_WHITE: Color = Color::Rgb(0xFF, 0xFF, 0xFF);

pub(super) const DIM_BLACK: Color = Color::Rgb(0x1B, 0x1A, 0x23);
pub(super) const DIM_RED: Color = Color::Rgb(0xCC, 0x77, 0x66);
pub(super) const DIM_GREEN: Color = Color::Rgb(0x6E, 0xCC, 0x66);
pub(super) const DIM_YELLOW: Color = Color::Rgb(0xCC, 0xCC, 0x66);
pub(super) const DIM_BLUE: Color = Color::Rgb(0x77, 0x66, 0xCC);
pub(super) const DIM_MAGENTA: Color = Color::Rgb(0xCC, 0x66, 0x99);
pub(super) const DIM_CYAN: Color = Color::Rgb(0x66, 0xCC, 0xBB);
pub(super) const DIM_WHITE: Color = Color::Rgb(0xC6, 0xC6, 0xC2);

pub(super) const BACKGROUND: Color = BLACK;
pub(super) const FOREGROUND: Color = WHITE;
pub(super) const COMMENT: Color = Color::Rgb(0x79, 0x70, 0xA9);
pub(super) const SELECTION: Color = Color::Rgb(0x45, 0x41, 0x58);
pub(super) const CURSOR: Color = COMMENT;
pub(super) const ORANGE: Color = Color::Rgb(0xFF, 0xCA, 0x80);
pub(super) const PINK: Color = MAGENTA;
pub(super) const PURPLE: Color = BLUE;

pub(super) const APP_BG: Color = BACKGROUND;
pub(super) const TEXT: Color = FOREGROUND;
pub(super) const MUTED_TEXT: Color = COMMENT;
pub(super) const SUBTLE_TEXT: Color = COMMENT;
pub(super) const ACCENT: Color = YELLOW;
pub(super) const ERROR: Color = RED;
pub(super) const MODAL_BG: Color = BACKGROUND;
pub(super) const HIGHLIGHT_BG: Color = SELECTION;
pub(super) const PROMPT_BG: Color = Color::Rgb(0x2B, 0x29, 0x37);
pub(super) const DIFF_ADDITION_BG: Color = Color::Rgb(0x2A, 0x3B, 0x34);
pub(super) const DIFF_DELETION_BG: Color = Color::Rgb(0x3D, 0x2B, 0x34);

pub(super) fn prompt_style() -> Style {
    Style::default().fg(TEXT).bg(PROMPT_BG)
}

pub(super) fn prompt_marker_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(super) fn bash_prompt_marker_style() -> Style {
    Style::default().fg(ORANGE).add_modifier(Modifier::BOLD)
}

pub(super) fn input_border_style() -> Style {
    Style::default().fg(MUTED_TEXT)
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

pub(super) fn thinking_label_style() -> Style {
    Style::default()
        .fg(DIM_BLUE)
        .add_modifier(Modifier::ITALIC | Modifier::BOLD | Modifier::DIM)
}

pub(super) fn thinking_body_style() -> Style {
    Style::default()
        .fg(COMMENT)
        .add_modifier(Modifier::ITALIC | Modifier::DIM)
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

pub(super) fn heading_style(_level: u8) -> Style {
    Style::default().fg(PINK).add_modifier(Modifier::BOLD)
}

pub(super) fn inline_code_style() -> Style {
    Style::default().fg(ORANGE)
}

pub(super) fn link_style() -> Style {
    Style::default().fg(CYAN).add_modifier(Modifier::UNDERLINED)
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

pub(super) fn table_border_style() -> Style {
    Style::default().fg(BRIGHT_BLACK)
}

pub(super) fn table_header_style() -> Style {
    Style::default().fg(TEXT).add_modifier(Modifier::BOLD)
}

pub(super) fn table_cell_style() -> Style {
    Style::default().fg(TEXT)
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
        assert_eq!(BLACK, Color::Rgb(0x22, 0x21, 0x2C));
        assert_eq!(RED, Color::Rgb(0xFF, 0x95, 0x80));
        assert_eq!(GREEN, Color::Rgb(0x8A, 0xFF, 0x80));
        assert_eq!(YELLOW, Color::Rgb(0xFF, 0xFF, 0x80));
        assert_eq!(BLUE, Color::Rgb(0x95, 0x80, 0xFF));
        assert_eq!(MAGENTA, Color::Rgb(0xFF, 0x80, 0xBF));
        assert_eq!(CYAN, Color::Rgb(0x80, 0xFF, 0xEA));
        assert_eq!(WHITE, Color::Rgb(0xF8, 0xF8, 0xF2));
        assert_eq!(BRIGHT_BLACK, Color::Rgb(0x50, 0x4C, 0x67));
        assert_eq!(BRIGHT_RED, Color::Rgb(0xFF, 0xAA, 0x99));
        assert_eq!(BRIGHT_GREEN, Color::Rgb(0xA2, 0xFF, 0x99));
        assert_eq!(BRIGHT_YELLOW, Color::Rgb(0xFF, 0xFF, 0x99));
        assert_eq!(BRIGHT_BLUE, Color::Rgb(0xAA, 0x99, 0xFF));
        assert_eq!(BRIGHT_MAGENTA, Color::Rgb(0xFF, 0x99, 0xCC));
        assert_eq!(BRIGHT_CYAN, Color::Rgb(0x99, 0xFF, 0xEE));
        assert_eq!(BRIGHT_WHITE, Color::Rgb(0xFF, 0xFF, 0xFF));
        assert_eq!(DIM_BLACK, Color::Rgb(0x1B, 0x1A, 0x23));
        assert_eq!(DIM_RED, Color::Rgb(0xCC, 0x77, 0x66));
        assert_eq!(DIM_GREEN, Color::Rgb(0x6E, 0xCC, 0x66));
        assert_eq!(DIM_YELLOW, Color::Rgb(0xCC, 0xCC, 0x66));
        assert_eq!(DIM_BLUE, Color::Rgb(0x77, 0x66, 0xCC));
        assert_eq!(DIM_MAGENTA, Color::Rgb(0xCC, 0x66, 0x99));
        assert_eq!(DIM_CYAN, Color::Rgb(0x66, 0xCC, 0xBB));
        assert_eq!(DIM_WHITE, Color::Rgb(0xC6, 0xC6, 0xC2));
        assert_eq!(BACKGROUND, Color::Rgb(0x22, 0x21, 0x2C));
        assert_eq!(FOREGROUND, Color::Rgb(0xF8, 0xF8, 0xF2));
        assert_eq!(COMMENT, Color::Rgb(0x79, 0x70, 0xA9));
        assert_eq!(SELECTION, Color::Rgb(0x45, 0x41, 0x58));
        assert_eq!(CURSOR, Color::Rgb(0x79, 0x70, 0xA9));
        assert_eq!(ORANGE, Color::Rgb(0xFF, 0xCA, 0x80));
        assert_eq!(PINK, MAGENTA);
        assert_eq!(PURPLE, BLUE);
        assert_eq!(PROMPT_BG, Color::Rgb(0x2B, 0x29, 0x37));
        assert_eq!(DIFF_ADDITION_BG, Color::Rgb(0x2A, 0x3B, 0x34));
        assert_eq!(DIFF_DELETION_BG, Color::Rgb(0x3D, 0x2B, 0x34));
    }

    #[test]
    fn role_styles_map_to_dracula_semantics() {
        assert_eq!(prompt_style().fg, Some(FOREGROUND));
        assert_eq!(prompt_style().bg, Some(PROMPT_BG));
        assert_eq!(prompt_marker_style().fg, Some(YELLOW));
        assert_eq!(bash_prompt_marker_style().fg, Some(ORANGE));
        assert_eq!(input_border_style().fg, Some(MUTED_TEXT));
        assert_eq!(user_marker_style().fg, Some(GREEN));
        assert_eq!(assistant_marker_style().fg, Some(PURPLE));
        assert_eq!(system_marker_style().fg, Some(ORANGE));
        assert_eq!(tool_name_style().fg, Some(CYAN));
        assert_eq!(table_border_style().fg, Some(BRIGHT_BLACK));
        assert_eq!(table_header_style().fg, Some(FOREGROUND));
        assert_eq!(table_cell_style().fg, Some(FOREGROUND));
        assert!(user_marker_style().add_modifier.contains(Modifier::BOLD));
        assert!(table_header_style().add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn heading_levels_share_one_visual_style() {
        let heading = heading_style(1);

        assert_eq!(heading.fg, Some(PINK));
        assert!(heading.add_modifier.contains(Modifier::BOLD));
        assert!(!heading.add_modifier.contains(Modifier::ITALIC));
        for level in 2..=6 {
            assert_eq!(heading_style(level), heading);
        }
    }
}
