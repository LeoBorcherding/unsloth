use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};
use unicode_width::UnicodeWidthStr;

use crate::commands::{CommandItem, CommandPalette};

use super::super::{
    layout::pad_to_width,
    theme::{APP_BG, HIGHLIGHT_BG, MODAL_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    DialogLayout, dialog_layout, modal_block, render_dialog_header, render_inline_editor,
};

const COMMAND_DIALOG_WIDTH: u16 = 62;
const COMMAND_DIALOG_HEIGHT: u16 = 14;
const COMMAND_VISIBLE_ROWS: u16 = 5;
const COMMAND_HEADER_LABEL: &str = "Commands";

pub(super) fn render_command_palette(
    commands: &CommandPalette,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let layout = command_dialog_layout(area);
    Clear.render(layout.modal, buf);
    let block = modal_block();
    block.render(layout.modal, buf);

    render_dialog_header(COMMAND_HEADER_LABEL, layout.header, buf);
    render_inline_editor(&commands.filter, layout.input, cursor_visible, buf);

    let command_lines = command_lines(
        &commands.filtered_commands(),
        commands.selected,
        layout.list.width,
    );
    Paragraph::new(command_lines)
        .style(Style::default().fg(TEXT).bg(MODAL_BG))
        .render(layout.list, buf);

    Paragraph::new(Span::styled(
        "↑/↓ choose · enter confirm · esc cancel",
        Style::default().fg(SUBTLE_TEXT).bg(MODAL_BG),
    ))
    .render(layout.footer, buf);
}

fn command_dialog_layout(area: Rect) -> DialogLayout {
    dialog_layout(
        area,
        COMMAND_DIALOG_WIDTH,
        COMMAND_DIALOG_HEIGHT,
        COMMAND_VISIBLE_ROWS,
    )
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
                command_row_text(command.name, command.description, row_width),
                style,
            ))
        })
        .collect()
}

fn command_row_text(name: &str, description: &str, row_width: u16) -> String {
    let width = usize::from(row_width);
    let name_width = UnicodeWidthStr::width(name);
    let description_width = UnicodeWidthStr::width(description);

    if name_width + description_width >= width {
        return pad_to_width(format!("{name} {description}"), row_width);
    }

    let gap = width.saturating_sub(name_width + description_width);
    format!("{name}{}{description}", " ".repeat(gap))
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};
    use unicode_width::UnicodeWidthStr;

    use super::super::shell::{HEADER_ORNAMENT, test_support::buffer_row};
    use super::*;

    #[test]
    fn command_header_renders_inside_modal() {
        let commands = CommandPalette::new();
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        render_command_palette(&commands, area, true, &mut buffer);

        let layout = command_dialog_layout(area);
        let top_row = buffer_row(&buffer, area, layout.modal.y);
        let header_row = buffer_row(&buffer, area, layout.header.y);
        assert!(!top_row.contains(COMMAND_HEADER_LABEL));
        assert!(header_row.contains(COMMAND_HEADER_LABEL));
        assert!(header_row.contains(HEADER_ORNAMENT));
    }

    #[test]
    fn command_descriptions_align_to_right_edge() {
        let row = command_row_text("/login", "connect model provider", 40);
        let description_start = row
            .find("connect model provider")
            .expect("description should be present");

        assert!(row.starts_with("/login"));
        assert_eq!(UnicodeWidthStr::width(row.as_str()), 40);
        assert_eq!(description_start, 40 - "connect model provider".len());
    }

    #[test]
    fn command_rows_pad_to_available_width() {
        let rows = command_lines(
            &[CommandItem {
                id: crate::commands::CommandId::Login,
                name: "/login",
                description: "connect model provider",
            }],
            0,
            40,
        );

        assert_eq!(rows[0].width(), 40);
    }
}
