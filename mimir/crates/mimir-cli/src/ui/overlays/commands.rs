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
    theme::{accent_color, app_bg, modal_bg, subtle_color, text_color},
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

pub(in crate::ui) fn command_menu_height(commands: &CommandPalette, available_rows: u16) -> u16 {
    command_menu_rows(commands.filtered_commands().len(), available_rows)
}

pub(super) fn render_command_menu(
    commands: &CommandPalette,
    menu_area: Option<Rect>,
    buf: &mut Buffer,
) {
    let Some(menu_area) = menu_area.filter(|area| !area.is_empty()) else {
        return;
    };

    let filtered_commands = commands.filtered_commands();
    Clear.render(menu_area, buf);
    buf.set_style(menu_area, Style::default().fg(text_color()).bg(app_bg()));
    let list_area = menu_area;
    let command_lines = command_lines(
        &filtered_commands,
        command_content_width(list_area.width, COMMAND_HIGHLIGHT_SYMBOL),
        CommandRows::Inline,
        Some(app_bg()),
    );
    render_selectable_list(
        command_lines,
        selected_command_index(filtered_commands.len(), commands.selected),
        COMMAND_HIGHLIGHT_SYMBOL,
        list_area,
        Style::default().fg(text_color()).bg(app_bg()),
        command_row_style(Some(app_bg())),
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
                padded_name(&command.display_name(), name_width),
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
        .map(|command| usize::from(command.display_name().cell_width()))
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

    fn menu_area(commands: &CommandPalette, area: Rect, prompt_area: Rect) -> Rect {
        let height = command_menu_height(commands, prompt_area.y.saturating_sub(area.y));
        Rect::new(
            prompt_area.x,
            prompt_area.y.saturating_sub(height),
            prompt_area.width,
            height,
        )
    }

    fn inline_commands() -> CommandPalette {
        CommandPalette::inline(crate::commands::test_command_snapshot())
    }

    fn dialog_commands() -> CommandPalette {
        CommandPalette::dialog(crate::commands::test_command_snapshot())
    }

    fn command(name: &str) -> CommandItem {
        dialog_commands()
            .filtered_commands()
            .into_iter()
            .find(|command| command.name == name)
            .unwrap()
    }

    #[test]
    fn command_modal_row_geometry_style_matrix() {
        let commands = dialog_commands();
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);
        render_command_palette(&commands, area, true, &mut buffer);
        let layout = command_dialog_layout(area);
        let row_cases = [
            ("modal border excludes header", layout.modal.y, false, false),
            ("header is inside modal", layout.header.y, true, true),
        ];
        for (case, row, has_label, has_diagonal) in row_cases {
            let text = buffer_row(&buffer, area, row);
            assert_eq!(
                text.contains(COMMAND_HEADER_LABEL),
                has_label,
                "{case}: label"
            );
            assert_eq!(text.contains('╱'), has_diagonal, "{case}: diagonal");
        }

        let rows = command_lines(&[command("model")], 40, CommandRows::Inline, None);
        assert_eq!(rows[0].width(), 40, "command row fills available width");
        let style = command_row_style(None);
        assert_eq!(style.fg, Some(accent_color()), "selected row accent");
        assert_eq!(style.bg, None, "selected inline row has no background");
        assert!(
            style.add_modifier.contains(Modifier::BOLD),
            "selected row emphasis"
        );
    }

    #[test]
    fn inline_command_rows_show_command_and_description() {
        let command = command("sessions");
        let row = command_row_text(&command, 40, CommandRows::Inline, 14);
        let description_start = row
            .find("Switch session")
            .expect("description should be present");

        assert!(row.starts_with("/sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
        assert_eq!(row[..description_start].cell_width(), 14);
    }

    #[test]
    fn inline_menu_renders_above_prompt_with_command_names() {
        let mut commands = inline_commands();
        commands.selected = 1;
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);

        render_command_menu(
            &commands,
            Some(menu_area(&commands, area, prompt_area)),
            &mut buffer,
        );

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
        let mut commands = inline_commands();
        commands.filter.insert_str("effort high");
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);

        render_command_menu(
            &commands,
            Some(menu_area(&commands, area, prompt_area)),
            &mut buffer,
        );

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("/effort"));
        assert!(!text.contains("No commands found"));
    }

    #[test]
    fn inline_menu_clears_underlying_symbols_and_styles() {
        let commands = inline_commands();
        let area = Rect::new(0, 0, 80, 24);
        let prompt_area = Rect::new(2, 20, 76, 3);
        let mut buffer = Buffer::empty(area);
        for cell in &mut buffer.content {
            cell.set_symbol("─");
            cell.set_bg(Color::Red);
            cell.set_style(Style::default().add_modifier(Modifier::DIM | Modifier::CROSSED_OUT));
        }

        let menu = menu_area(&commands, area, prompt_area);
        render_command_menu(&commands, Some(menu), &mut buffer);
        for row in menu.top()..menu.bottom() {
            for column in menu.left()..menu.right() {
                let cell = &buffer[(column, row)];
                assert_eq!(cell.bg, app_bg());
                assert!(
                    !cell
                        .modifier
                        .intersects(Modifier::DIM | Modifier::CROSSED_OUT)
                );
            }
        }
        assert_ne!(buffer[(menu.x, menu.y)].symbol(), "─");
    }

    #[test]
    fn dialog_renders_descriptions_without_command_names() {
        let commands = dialog_commands();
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
