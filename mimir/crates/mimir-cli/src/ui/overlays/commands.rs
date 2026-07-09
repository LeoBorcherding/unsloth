use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::commands::{CommandItem, CommandPalette};

use super::super::{
    inline_menu::inline_menu_block,
    layout::pad_to_width,
    theme::{accent_color, modal_bg, subtle_color, text_color},
};
use super::shell::{
    DIALOG_SELECTION_SYMBOL, DialogLayout, dialog_layout, render_dialog_header,
    render_inline_editor, render_modal_frame, render_selectable_list,
};

const COMMAND_DIALOG_WIDTH: u16 = 62;
const COMMAND_DIALOG_HEIGHT: u16 = 15;
const COMMAND_VISIBLE_ROWS: u16 = 6;
const COMMAND_MENU_MAX_ROWS: u16 = 8;
const COMMAND_DESCRIPTION_GAP: usize = 4;
const COMMAND_HEADER_LABEL: &str = "Commands";
const COMMAND_HIGHLIGHT_SYMBOL: &str = DIALOG_SELECTION_SYMBOL;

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

    render_dialog_header(COMMAND_HEADER_LABEL, layout.header, buf);
    render_inline_editor(&commands.filter, layout.input, cursor_visible, buf);

    let filtered_commands = commands.filtered_commands();
    let command_lines = command_lines(
        &filtered_commands,
        command_content_width(layout.list.width, COMMAND_HIGHLIGHT_SYMBOL),
        CommandRows::Dialog,
        Some(modal_bg()),
    );
    render_selectable_list(
        command_lines,
        selected_command_index(filtered_commands.len(), commands.selected),
        COMMAND_HIGHLIGHT_SYMBOL,
        layout.list,
        Style::default().fg(text_color()).bg(modal_bg()),
        command_row_style(Some(modal_bg())),
        buf,
    );

    Paragraph::new(Span::styled(
        "↑/↓ choose · enter confirm · esc cancel",
        Style::default().fg(subtle_color()).bg(modal_bg()),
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
    let menu_block = inline_menu_block();
    let list_area = menu_block.inner(menu_area);

    menu_block.render(menu_area, buf);
    let command_lines = command_lines(
        &filtered_commands,
        command_content_width(list_area.width, COMMAND_HIGHLIGHT_SYMBOL),
        CommandRows::Inline,
        None,
    );
    render_selectable_list(
        command_lines,
        selected_command_index(filtered_commands.len(), commands.selected),
        COMMAND_HIGHLIGHT_SYMBOL,
        list_area,
        Style::default().fg(text_color()),
        command_row_style(None),
        buf,
    );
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
    row_width: u16,
    rows: CommandRows,
    bg: Option<Color>,
) -> Vec<Line<'static>> {
    if commands.is_empty() {
        return vec![empty_command_line("No commands found", row_width, bg)];
    }

    let name_width = inline_name_width(commands);

    commands
        .iter()
        .map(|command| {
            Line::from(Span::styled(
                command_row_text(command, row_width, rows, name_width),
                command_text_style(text_color(), bg),
            ))
        })
        .collect()
}

fn command_row_text(
    command: &CommandItem,
    row_width: u16,
    rows: CommandRows,
    name_width: usize,
) -> String {
    let row = match rows {
        CommandRows::Inline => {
            format!(
                "{}{}",
                padded_name(command.name, name_width),
                command.description,
            )
        }
        CommandRows::Dialog => command.description.to_string(),
    };
    pad_to_width(row, row_width)
}

fn command_content_width(row_width: u16, highlight_symbol: &str) -> u16 {
    let highlight_width = highlight_symbol.cell_width();
    row_width.saturating_sub(highlight_width)
}

const fn selected_command_index(command_count: usize, selected: usize) -> Option<usize> {
    if command_count == 0 {
        None
    } else {
        Some(selected)
    }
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

fn empty_command_line(message: &str, row_width: u16, bg: Option<Color>) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        command_text_style(subtle_color(), bg),
    ))
}

fn command_row_style(bg: Option<Color>) -> Style {
    command_text_style(accent_color(), bg).add_modifier(Modifier::BOLD)
}

fn command_text_style(fg: Color, bg: Option<Color>) -> Style {
    let style = Style::default().fg(fg);
    if let Some(bg) = bg {
        style.bg(bg)
    } else {
        style
    }
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, buffer::CellWidth, layout::Rect};

    use super::super::shell::test_support::buffer_row;
    use super::*;
    use crate::ui::theme::input_border_style;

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
        assert!(header_row.contains('╱'));
    }

    #[test]
    fn inline_command_rows_show_command_and_description() {
        let command = CommandItem {
            id: crate::commands::CommandId::Sessions,
            name: "/sessions",
            description: "Switch session",
        };
        let row = command_row_text(&command, 40, CommandRows::Inline, 14);
        let description_start = row
            .find("Switch session")
            .expect("description should be present");

        assert!(row.starts_with("/sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
        assert_eq!(row[..description_start].cell_width(), 14);
    }

    #[test]
    fn dialog_command_rows_show_description_only() {
        let command = CommandItem {
            id: crate::commands::CommandId::Sessions,
            name: "/sessions",
            description: "Switch session",
        };
        let row = command_row_text(&command, 40, CommandRows::Dialog, 14);

        assert!(row.starts_with("Switch session"));
        assert!(!row.contains("/sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
    }

    #[test]
    fn command_rows_pad_to_available_width() {
        let rows = command_lines(
            &[CommandItem {
                id: crate::commands::CommandId::Model,
                name: "/model",
                description: "Select model",
            }],
            40,
            CommandRows::Inline,
            None,
        );

        assert_eq!(rows[0].width(), 40);
    }

    #[test]
    fn selected_command_rows_use_accent_style() {
        let style = command_row_style(None);

        assert_eq!(style.fg, Some(accent_color()));
        assert_eq!(style.bg, None);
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
        assert!(text.contains(COMMAND_HIGHLIGHT_SYMBOL));
    }

    #[test]
    fn inline_menu_keeps_effort_command_visible_with_argument() {
        let mut commands = CommandPalette::inline();
        commands.filter.insert_str("effort high");
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);

        render_command_menu(&commands, area, prompt_area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("/effort"));
        assert!(!text.contains("No commands found"));
    }

    #[test]
    fn inline_menu_uses_muted_left_marker_without_background() {
        let commands = CommandPalette::inline();
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);

        render_command_menu(&commands, area, prompt_area, &mut buffer);

        let visible_rows = command_menu_rows(
            commands.filtered_commands().len(),
            prompt_area.y.saturating_sub(area.y),
        );
        let menu_y = prompt_area.y.saturating_sub(visible_rows);
        let top_left = &buffer[(prompt_area.x, menu_y)];
        assert_eq!(top_left.symbol(), "▌");
        assert_eq!(top_left.fg, input_border_style().fg.unwrap_or(Color::Reset));
        assert_eq!(top_left.bg, Color::Reset);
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
