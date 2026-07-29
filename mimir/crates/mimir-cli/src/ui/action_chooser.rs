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

    fn char_index(value: &str, needle: &str) -> Option<usize> {
        value
            .find(needle)
            .map(|byte_index| value[..byte_index].chars().count())
    }

    #[test]
    fn action_chooser_geometry_and_selection_matrix() {
        let choices = [
            choice("First", "First description.", true),
            choice("Much longer label", "Second description.", false),
        ];
        let expected_rows = [
            "",
            "  Choose one",
            "",
            "→ 1. First                First description.",
            "  2. Much longer label    Second description.",
            "",
        ];

        for (case, height, visible_rows) in [("normal height", 6, 6), ("minimum height", 4, 4)] {
            let area = Rect::new(0, 0, 48, height);
            let mut buffer = Buffer::empty(area);
            render_action_chooser("Choose one", &choices, area, &mut buffer);
            let actual = (0..height)
                .map(|row| row_text(&buffer, area, row))
                .collect::<Vec<_>>();
            let expected = expected_rows[..visible_rows]
                .iter()
                .map(|row| format!("{row:<48}"))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{case}: exact row geometry");
        }

        let area = Rect::new(0, 0, 48, 6);
        let mut buffer = Buffer::empty(area);
        render_action_chooser("Choose one", &choices, area, &mut buffer);
        assert_eq!(buffer[(0, 3)].symbol(), "→", "selected marker");
        assert_eq!(buffer[(0, 3)].fg, super::super::theme::accent_color());
        assert!(
            buffer[(0, 3)]
                .modifier
                .contains(ratatui::style::Modifier::BOLD)
        );
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.bg != super::super::theme::highlight_bg())
        );
        assert_eq!(char_index(&row_text(&buffer, area, 1), "Choose"), Some(2));
        assert_eq!(
            char_index(&row_text(&buffer, area, 3), "First description."),
            Some(26)
        );
        assert_eq!(
            char_index(&row_text(&buffer, area, 4), "Second description."),
            Some(26)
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
