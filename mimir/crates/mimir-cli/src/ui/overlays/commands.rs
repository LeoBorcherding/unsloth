use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph, Widget},
};

use crate::commands::{CommandItem, CommandPalette};

use super::super::{
    layout::pad_to_width,
    theme::{ACCENT, MODAL_BG, PROMPT_BG, SUBTLE_TEXT, TEXT},
};
use super::shell::{
    COMMAND_HEADER_RUNES, DialogLayout, dialog_layout, render_dialog_header, render_inline_editor,
    render_modal_frame, visible_list_start,
};

const COMMAND_DIALOG_WIDTH: u16 = 62;
const COMMAND_DIALOG_HEIGHT: u16 = 14;
const COMMAND_VISIBLE_ROWS: u16 = 5;
const COMMAND_MENU_MAX_ROWS: u16 = 8;
const COMMAND_DESCRIPTION_GAP: usize = 4;
const COMMAND_HEADER_LABEL: &str = "Commands";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandRows {
    Inline,
    Dialog,
}

pub(super) fn render_command_palette(
    commands: &CommandPalette,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let layout = command_dialog_layout(area);
    render_modal_frame(layout.modal, buf);

    render_dialog_header(
        COMMAND_HEADER_LABEL,
        COMMAND_HEADER_RUNES,
        layout.header,
        buf,
    );
    render_inline_editor(&commands.filter, layout.input, cursor_visible, buf);

    let command_lines = command_lines(
        &commands.filtered_commands(),
        commands.selected,
        layout.list.width,
        layout.list.height,
        CommandRows::Dialog,
        MODAL_BG,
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

pub(super) fn render_command_menu(
    commands: &CommandPalette,
    area: Rect,
    prompt_area: Rect,
    buf: &mut Buffer,
) {
    let available_rows = prompt_area.y.saturating_sub(area.y);
    if available_rows == 0 {
        return;
    }

    let filtered_commands = commands.filtered_commands();
    let visible_rows = command_menu_rows(filtered_commands.len(), available_rows);
    let menu_area = Rect::new(
        prompt_area.x,
        prompt_area.y.saturating_sub(visible_rows),
        prompt_area.width,
        visible_rows,
    );

    Clear.render(menu_area, buf);
    let command_lines = command_lines(
        &filtered_commands,
        commands.selected,
        menu_area.width,
        menu_area.height,
        CommandRows::Inline,
        PROMPT_BG,
    );
    Paragraph::new(command_lines)
        .style(Style::default().fg(TEXT).bg(PROMPT_BG))
        .render(menu_area, buf);
}

fn command_dialog_layout(area: Rect) -> DialogLayout {
    dialog_layout(
        area,
        COMMAND_DIALOG_WIDTH,
        COMMAND_DIALOG_HEIGHT,
        COMMAND_VISIBLE_ROWS,
    )
}

fn command_menu_rows(command_count: usize, available_rows: u16) -> u16 {
    let row_count = if command_count == 0 {
        1
    } else {
        u16::try_from(command_count).unwrap_or(u16::MAX)
    };
    row_count.min(COMMAND_MENU_MAX_ROWS).min(available_rows)
}

fn command_lines(
    commands: &[CommandItem],
    selected: usize,
    row_width: u16,
    visible_rows: u16,
    rows: CommandRows,
    bg: Color,
) -> Vec<Line<'static>> {
    if commands.is_empty() {
        return vec![empty_command_line("No commands found", row_width, bg)];
    }

    let visible_rows = usize::from(visible_rows);
    let start = visible_list_start(selected, visible_rows);
    let name_width = inline_name_width(commands);

    commands
        .iter()
        .enumerate()
        .skip(start)
        .take(visible_rows)
        .map(|(index, command)| {
            let selected = index == selected;
            Line::from(Span::styled(
                command_row_text(command, row_width, rows, name_width, selected),
                command_row_style(selected, bg),
            ))
        })
        .collect()
}

fn command_row_text(
    command: &CommandItem,
    row_width: u16,
    rows: CommandRows,
    name_width: usize,
    selected: bool,
) -> String {
    let prefix = if selected { "→ " } else { "  " };
    let row = match rows {
        CommandRows::Inline => {
            format!(
                "{prefix}{}{}",
                padded_name(command.name, name_width),
                command.description,
            )
        }
        CommandRows::Dialog => format!("{prefix}{}", command.description),
    };
    pad_to_width(row, row_width)
}

fn padded_name(name: &str, name_width: usize) -> String {
    let width = usize::from(name.cell_width());
    let padding = name_width.saturating_sub(width);
    format!("{name}{}", " ".repeat(padding))
}

fn inline_name_width(commands: &[CommandItem]) -> usize {
    commands
        .iter()
        .map(|command| usize::from(command.name.cell_width()))
        .max()
        .unwrap_or_default()
        .saturating_add(COMMAND_DESCRIPTION_GAP)
}

fn empty_command_line(message: &str, row_width: u16, bg: Color) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(SUBTLE_TEXT).bg(bg),
    ))
}

fn command_row_style(selected: bool, bg: Color) -> Style {
    if selected {
        Style::default()
            .fg(ACCENT)
            .bg(bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(TEXT).bg(bg)
    }
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, buffer::CellWidth, layout::Rect};

    use super::super::shell::{COMMAND_HEADER_RUNES, test_support::buffer_row};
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
        assert!(header_row.contains(COMMAND_HEADER_RUNES[0]));
    }

    #[test]
    fn inline_command_rows_show_command_and_description() {
        let command = CommandItem {
            id: crate::commands::CommandId::Sessions,
            name: "/sessions",
            description: "Switch session",
        };
        let row = command_row_text(&command, 40, CommandRows::Inline, 14, true);
        let description_start = row
            .find("Switch session")
            .expect("description should be present");

        assert!(row.starts_with("→ /sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
        assert_eq!(row[..description_start].cell_width(), 16);
    }

    #[test]
    fn dialog_command_rows_show_description_only() {
        let command = CommandItem {
            id: crate::commands::CommandId::Sessions,
            name: "/sessions",
            description: "Switch session",
        };
        let row = command_row_text(&command, 40, CommandRows::Dialog, 14, true);

        assert!(row.starts_with("→ Switch session"));
        assert!(!row.contains("/sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
    }

    #[test]
    fn command_rows_pad_to_available_width() {
        let rows = command_lines(
            &[CommandItem {
                id: crate::commands::CommandId::Login,
                name: "/login",
                description: "Connect model",
            }],
            0,
            40,
            5,
            CommandRows::Inline,
            PROMPT_BG,
        );

        assert_eq!(rows[0].width(), 40);
    }

    #[test]
    fn selected_command_rows_use_accent_style() {
        let style = command_row_style(true, PROMPT_BG);

        assert_eq!(style.fg, Some(ACCENT));
        assert!(style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn inline_menu_renders_above_prompt_with_command_names() {
        let mut commands = CommandPalette::inline();
        commands.selected = 1;
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);

        render_command_menu(&commands, area, prompt_area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("/sessions"));
        assert!(text.contains("Switch session"));
        assert!(text.contains("→"));
    }

    #[test]
    fn dialog_renders_descriptions_without_command_names() {
        let commands = CommandPalette::dialog();
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        render_command_palette(&commands, area, true, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("Switch session"));
        assert!(!text.contains("/sessions"));
    }
}
