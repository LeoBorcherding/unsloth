use std::borrow::Cow;

use cersei_types::text::take_chars;
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use super::{
    layout::pad_to_width,
    theme::{accent_color, prompt_style, subtle_color, text_color},
};

const CHOOSER_DESCRIPTION_GAP: usize = 4;
const CHOOSER_MARKER_WIDTH: u16 = 2;

#[derive(Clone, Debug)]
pub(super) struct ActionChoice<'a> {
    pub(super) label: &'a str,
    pub(super) description: Cow<'a, str>,
    pub(super) selected: bool,
}

pub(super) fn action_chooser_height(choice_count: usize) -> u16 {
    u16::try_from(choice_count)
        .unwrap_or(u16::MAX)
        .saturating_add(4)
}

pub(super) fn render_action_chooser(
    title: &str,
    choices: &[ActionChoice<'_>],
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }

    render_title(title, area, 1, buf);

    let label_width = choices
        .iter()
        .enumerate()
        .map(|(index, choice)| numbered_label(index, choice.label).chars().count())
        .max()
        .unwrap_or_default();

    for (index, choice) in choices.iter().enumerate() {
        let row = u16::try_from(index).unwrap_or(u16::MAX).saturating_add(3);
        if row >= area.height {
            break;
        }
        let y = area.y.saturating_add(row);
        Paragraph::new(choice_line(index, choice, label_width, area.width))
            .render(Rect::new(area.x, y, area.width, 1), buf);
    }
}

fn render_title(title: &str, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }

    let x_offset = CHOOSER_MARKER_WIDTH.min(area.width);
    let width = area.width.saturating_sub(x_offset);
    Paragraph::new(Span::styled(
        pad_to_width(title.to_string(), width),
        prompt_style()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD),
    ))
    .render(
        Rect::new(
            area.x.saturating_add(x_offset),
            area.y.saturating_add(row),
            width,
            1,
        ),
        buf,
    );
}

fn choice_line(
    index: usize,
    choice: &ActionChoice<'_>,
    label_width: usize,
    width: u16,
) -> Line<'static> {
    let selected_style = prompt_style()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD);
    let selected_description_style = prompt_style().fg(accent_color());
    let label_style = if choice.selected {
        selected_style
    } else {
        prompt_style().fg(text_color())
    };
    let description_style = if choice.selected {
        selected_description_style
    } else {
        prompt_style().fg(subtle_color())
    };
    let prefix = if choice.selected { "→ " } else { "  " };
    let label = numbered_label(index, choice.label);
    let prefix_width = prefix.chars().count();
    let label_text_width = label.chars().count();
    let description_column = prefix_width
        .saturating_add(label_width)
        .saturating_add(CHOOSER_DESCRIPTION_GAP);
    let mut spans = vec![
        Span::styled(prefix.to_string(), selected_marker_style(choice.selected)),
        Span::styled(label, label_style),
    ];

    let width = usize::from(width);
    if width > description_column && !choice.description.is_empty() {
        let padding = description_column.saturating_sub(prefix_width + label_text_width);
        spans.push(Span::styled(" ".repeat(padding), prompt_style()));
        let remaining_width = width.saturating_sub(description_column);
        let description = take_chars(&choice.description, remaining_width);
        if !description.is_empty() {
            spans.push(Span::styled(description, description_style));
        }
    }

    Line::from(spans)
}

fn selected_marker_style(selected: bool) -> Style {
    if selected {
        prompt_style()
            .fg(accent_color())
            .add_modifier(Modifier::BOLD)
    } else {
        prompt_style().fg(text_color())
    }
}

fn numbered_label(index: usize, label: &str) -> String {
    format!("{}. {label}", index.saturating_add(1))
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use super::*;

    fn choice(
        label: &'static str,
        description: &'static str,
        selected: bool,
    ) -> ActionChoice<'static> {
        ActionChoice {
            label,
            description: Cow::Borrowed(description),
            selected,
        }
    }

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    fn row_is_blank(buffer: &Buffer, area: Rect, row: u16) -> bool {
        (area.x..area.right()).all(|column| buffer[(column, row)].symbol() == " ")
    }

    fn char_index(value: &str, needle: &str) -> Option<usize> {
        value
            .find(needle)
            .map(|byte_index| value[..byte_index].chars().count())
    }

    #[test]
    fn renders_blank_title_blank_options_blank_shape() {
        let area = Rect::new(0, 0, 48, 6);
        let mut buffer = Buffer::empty(area);
        let choices = [
            choice("First", "Pick the first option.", true),
            choice("Second", "Pick the second option.", false),
        ];

        render_action_chooser("Choose one", &choices, area, &mut buffer);

        assert!(row_is_blank(&buffer, area, 0));
        assert_eq!(row_text(&buffer, area, 1).trim(), "Choose one");
        assert!(row_is_blank(&buffer, area, 2));
        assert!(row_text(&buffer, area, 3).starts_with("→ 1. First"));
        assert!(row_text(&buffer, area, 4).starts_with("  2. Second"));
        assert!(row_is_blank(&buffer, area, 5));
    }

    #[test]
    fn aligns_title_to_option_number() {
        let area = Rect::new(0, 0, 48, 5);
        let mut buffer = Buffer::empty(area);
        let choices = [choice("First option", "", true)];

        render_action_chooser("Choose one", &choices, area, &mut buffer);

        assert_eq!(
            char_index(&row_text(&buffer, area, 1), "Choose"),
            char_index(&row_text(&buffer, area, 3), "1.")
        );
    }

    #[test]
    fn selected_row_uses_marker_accent_bold_and_no_highlight_background() {
        let area = Rect::new(0, 0, 48, 5);
        let mut buffer = Buffer::empty(area);
        let choices = [
            choice("First", "Pick the first option.", false),
            choice("Second", "Pick the second option.", true),
        ];

        render_action_chooser("Choose one", &choices, area, &mut buffer);

        assert_eq!(buffer[(0, 4)].symbol(), "→");
        assert_eq!(buffer[(0, 4)].fg, super::super::theme::accent_color());
        assert!(
            buffer[(0, 4)]
                .modifier
                .contains(ratatui::style::Modifier::BOLD)
        );
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg != super::super::theme::highlight_bg())
        );
    }

    #[test]
    fn aligns_descriptions_to_fixed_column() {
        let area = Rect::new(0, 0, 64, 6);
        let mut buffer = Buffer::empty(area);
        let choices = [
            choice("Short", "First description.", true),
            choice("Much longer label", "Second description.", false),
        ];

        render_action_chooser("Choose one", &choices, area, &mut buffer);

        assert_eq!(
            char_index(&row_text(&buffer, area, 3), "First"),
            char_index(&row_text(&buffer, area, 4), "Second")
        );
    }

    #[test]
    fn truncates_or_omits_descriptions_on_narrow_widths() {
        let truncated_area = Rect::new(0, 0, 22, 5);
        let mut truncated_buffer = Buffer::empty(truncated_area);
        let choices = [
            choice("A", "Alpha", true),
            choice("Long label", "Beta", false),
        ];

        render_action_chooser(
            "Choose one",
            &choices,
            truncated_area,
            &mut truncated_buffer,
        );

        let truncated_row = row_text(&truncated_buffer, truncated_area, 3);
        assert!(truncated_row.contains("Alp"));
        assert!(!truncated_row.contains("Alpha"));

        let omitted_area = Rect::new(0, 0, 19, 5);
        let mut omitted_buffer = Buffer::empty(omitted_area);

        render_action_chooser("Choose one", &choices, omitted_area, &mut omitted_buffer);

        assert!(!row_text(&omitted_buffer, omitted_area, 3).contains("Alpha"));
    }
}
