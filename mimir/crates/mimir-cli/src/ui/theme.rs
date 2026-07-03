use ratatui::style::{Color, Modifier, Style};

// Blueberry-backed roles. Keep callers on semantic names so the palette can
// change without leaking terminal color-family names through the UI.
pub(super) const APP_BG: Color = Color::Rgb(0x24, 0x29, 0x38);
pub(super) const CHROME_BG: Color = Color::Rgb(0x1D, 0x21, 0x2F);
pub(super) const MODAL_BG: Color = CHROME_BG;
pub(super) const PROMPT_BG: Color = Color::Rgb(0x2A, 0x30, 0x40);
pub(super) const HIGHLIGHT_BG: Color = Color::Rgb(0x3C, 0x43, 0x5F);
pub(super) const BORDER: Color = Color::Rgb(0x39, 0x3F, 0x59);
pub(super) const TEXT: Color = Color::Rgb(0xE4, 0xF0, 0xFB);
pub(super) const MUTED_TEXT: Color = Color::Rgb(0x73, 0x90, 0xAA);
pub(super) const SUBTLE_TEXT: Color = Color::Rgb(0x50, 0x64, 0x77);
pub(super) const ACCENT: Color = Color::Rgb(0x27, 0xE8, 0xA7);
pub(super) const LINK: Color = Color::Rgb(0x32, 0xAE, 0x85);
pub(super) const INFO: Color = Color::Rgb(0x91, 0xB4, 0xD5);
pub(super) const INFO_HIGHLIGHT: Color = Color::Rgb(0xAD, 0xD7, 0xFF);
pub(super) const WARNING: Color = Color::Rgb(0xFF, 0xCB, 0x6B);
pub(super) const ERROR: Color = Color::Rgb(0xDF, 0x45, 0x76);
pub(super) const SUCCESS: Color = ACCENT;
pub(super) const PLAN_TAB_BG: Color = HIGHLIGHT_BG;
pub(super) const TOOL_LEAD: Color = MUTED_TEXT;
pub(super) const TOOL_ACTIVITY_DETAIL: Color = MUTED_TEXT;
pub(super) const DIFF_ADDITION_TEXT: Color = ACCENT;
pub(super) const DIFF_DELETION_TEXT: Color = ERROR;
pub(super) const DIFF_ADDITION_BG: Color = Color::Rgb(0x24, 0x40, 0x45);
pub(super) const DIFF_DELETION_BG: Color = Color::Rgb(0x3A, 0x2C, 0x3F);

const PROMPT_MARKER: Color = ACCENT;
const SHELL_PROMPT_MARKER: Color = WARNING;
const USER_MARKER: Color = SUCCESS;
const ASSISTANT_MARKER: Color = INFO_HIGHLIGHT;
const HEADING: Color = INFO_HIGHLIGHT;
const INLINE_CODE: Color = ACCENT;
const QUOTE: Color = MUTED_TEXT;

pub(super) fn prompt_style() -> Style {
    Style::default().fg(TEXT).bg(PROMPT_BG)
}

pub(super) fn prompt_marker_style() -> Style {
    Style::default()
        .fg(PROMPT_MARKER)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn shell_prompt_marker_style() -> Style {
    Style::default()
        .fg(SHELL_PROMPT_MARKER)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn input_border_style() -> Style {
    Style::default().fg(BORDER)
}

pub(super) fn modal_border_style() -> Style {
    Style::default().fg(BORDER).bg(MODAL_BG)
}

pub(super) fn dialog_title_style() -> Style {
    Style::default()
        .fg(ACCENT)
        .bg(MODAL_BG)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn user_marker_style() -> Style {
    Style::default()
        .fg(USER_MARKER)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn assistant_marker_style() -> Style {
    Style::default()
        .fg(ASSISTANT_MARKER)
        .add_modifier(Modifier::BOLD)
}

pub(super) fn system_marker_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(super) fn muted_style() -> Style {
    Style::default().fg(MUTED_TEXT)
}

pub(super) fn body_style() -> Style {
    Style::default().fg(TEXT)
}

pub(super) fn thinking_label_style() -> Style {
    Style::default()
        .fg(INFO)
        .add_modifier(Modifier::ITALIC | Modifier::BOLD | Modifier::DIM)
}

pub(super) fn thinking_body_style() -> Style {
    Style::default()
        .fg(MUTED_TEXT)
        .add_modifier(Modifier::ITALIC | Modifier::DIM)
}

pub(super) fn block_border_style() -> Style {
    Style::default().fg(BORDER)
}

pub(super) fn running_style() -> Style {
    Style::default().fg(WARNING).add_modifier(Modifier::BOLD)
}

pub(super) fn error_style() -> Style {
    Style::default().fg(ERROR).add_modifier(Modifier::BOLD)
}

pub(super) fn heading_style(_level: u8) -> Style {
    Style::default().fg(HEADING).add_modifier(Modifier::BOLD)
}

pub(super) fn inline_code_style() -> Style {
    Style::default().fg(INLINE_CODE)
}

pub(super) fn link_style() -> Style {
    Style::default().fg(LINK).add_modifier(Modifier::UNDERLINED)
}

pub(super) fn list_marker_style() -> Style {
    Style::default().fg(LINK).add_modifier(Modifier::BOLD)
}

pub(super) fn blockquote_style() -> Style {
    Style::default().fg(QUOTE).add_modifier(Modifier::ITALIC)
}

pub(super) fn code_block_border_style() -> Style {
    Style::default().fg(BORDER)
}

pub(super) fn table_border_style() -> Style {
    Style::default().fg(BORDER)
}

pub(super) fn table_header_style() -> Style {
    Style::default().fg(TEXT).add_modifier(Modifier::BOLD)
}

pub(super) fn table_cell_style() -> Style {
    Style::default().fg(TEXT)
}

pub(super) fn tool_name_style() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(super) fn tool_lead_style() -> Style {
    Style::default().fg(TOOL_LEAD)
}

pub(super) fn tool_activity_detail_style() -> Style {
    Style::default().fg(TOOL_ACTIVITY_DETAIL)
}

pub(super) fn reference_mention_style() -> Style {
    Style::default().fg(LINK).add_modifier(Modifier::ITALIC)
}

pub(super) fn text_selection_style() -> Style {
    Style::default().fg(TEXT).bg(HIGHLIGHT_BG)
}
pub(super) fn cursor_style() -> Style {
    Style::default()
        .fg(APP_BG)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blueberry_roles_use_expected_rgb_values() {
        assert_eq!(APP_BG, Color::Rgb(0x24, 0x29, 0x38));
        assert_eq!(CHROME_BG, Color::Rgb(0x1D, 0x21, 0x2F));
        assert_eq!(MODAL_BG, CHROME_BG);
        assert_eq!(PROMPT_BG, Color::Rgb(0x2A, 0x30, 0x40));
        assert_eq!(HIGHLIGHT_BG, Color::Rgb(0x3C, 0x43, 0x5F));
        assert_eq!(BORDER, Color::Rgb(0x39, 0x3F, 0x59));
        assert_eq!(TEXT, Color::Rgb(0xE4, 0xF0, 0xFB));
        assert_eq!(MUTED_TEXT, Color::Rgb(0x73, 0x90, 0xAA));
        assert_eq!(SUBTLE_TEXT, Color::Rgb(0x50, 0x64, 0x77));
        assert_eq!(ACCENT, Color::Rgb(0x27, 0xE8, 0xA7));
        assert_eq!(LINK, Color::Rgb(0x32, 0xAE, 0x85));
        assert_eq!(INFO, Color::Rgb(0x91, 0xB4, 0xD5));
        assert_eq!(INFO_HIGHLIGHT, Color::Rgb(0xAD, 0xD7, 0xFF));
        assert_eq!(WARNING, Color::Rgb(0xFF, 0xCB, 0x6B));
        assert_eq!(ERROR, Color::Rgb(0xDF, 0x45, 0x76));
        assert_eq!(SUCCESS, ACCENT);
        assert_eq!(PLAN_TAB_BG, HIGHLIGHT_BG);
        assert_eq!(TOOL_ACTIVITY_DETAIL, MUTED_TEXT);
        assert_eq!(DIFF_ADDITION_BG, Color::Rgb(0x24, 0x40, 0x45));
        assert_eq!(DIFF_DELETION_BG, Color::Rgb(0x3A, 0x2C, 0x3F));
    }

    #[test]
    fn role_styles_map_to_blueberry_semantics() {
        assert_eq!(prompt_style().fg, Some(TEXT));
        assert_eq!(prompt_style().bg, Some(PROMPT_BG));
        assert_eq!(prompt_marker_style().fg, Some(ACCENT));
        assert_eq!(shell_prompt_marker_style().fg, Some(WARNING));
        assert_eq!(input_border_style().fg, Some(BORDER));
        assert_eq!(user_marker_style().fg, Some(SUCCESS));
        assert_eq!(assistant_marker_style().fg, Some(INFO_HIGHLIGHT));
        assert_eq!(system_marker_style().fg, Some(ACCENT));
        assert_eq!(inline_code_style().fg, Some(ACCENT));
        assert_eq!(tool_name_style().fg, Some(ACCENT));
        assert_eq!(tool_lead_style().fg, Some(TOOL_LEAD));
        assert_eq!(tool_activity_detail_style().fg, Some(TOOL_ACTIVITY_DETAIL));
        assert_eq!(table_border_style().fg, Some(BORDER));
        assert_eq!(table_header_style().fg, Some(TEXT));
        assert_eq!(table_cell_style().fg, Some(TEXT));

        assert_eq!(text_selection_style().fg, Some(TEXT));
        assert_eq!(text_selection_style().bg, Some(HIGHLIGHT_BG));
        assert!(user_marker_style().add_modifier.contains(Modifier::BOLD));
        assert!(table_header_style().add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn heading_levels_share_one_visual_style() {
        let heading = heading_style(1);

        assert_eq!(heading.fg, Some(INFO_HIGHLIGHT));
        assert!(heading.add_modifier.contains(Modifier::BOLD));
        assert!(!heading.add_modifier.contains(Modifier::ITALIC));
        for level in 2..=6 {
            assert_eq!(heading_style(level), heading);
        }
    }
}
