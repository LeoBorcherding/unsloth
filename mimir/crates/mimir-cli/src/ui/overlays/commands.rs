use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Clear, Widget},
};

use crate::commands::{CommandItem, CommandPalette};

use super::super::{
    layout::pad_to_width,
    theme::{app_bg, modal_bg, subtle_color, text_color},
};
use super::shell::{
    DIALOG_SELECTION_SYMBOL, FamilyFrame, RowFocus, family_layout, render_editor,
    render_family_frame, render_message, render_rows, render_selectable_list, row_line,
    selectable_row_width,
};

const COMMAND_DIALOG_WIDTH: u16 = 76;
const COMMAND_MAX_BODY_ROWS: u16 = 12;
const COMMAND_MENU_MAX_ROWS: u16 = 8;
const COMMAND_DESCRIPTION_GAP: usize = 4;
const COMMAND_HIGHLIGHT_SYMBOL: &str = DIALOG_SELECTION_SYMBOL;
const NARROW_COMMAND_WIDTH: u16 = 44;

/// Below this body width rows keep only command names; the band shows the description.
fn is_narrow(area: Rect) -> bool {
    area.width.saturating_sub(8) < NARROW_COMMAND_WIDTH
}

fn command_frame(commands: &CommandPalette, area: Rect) -> FamilyFrame {
    let matches = commands.filtered_commands().len();
    FamilyFrame {
        title: "Commands".to_string(),
        badge: format!("{matches} command{}", if matches == 1 { "" } else { "s" }),
        width: COMMAND_DIALOG_WIDTH,
        body_rows: u16::try_from(commands.available_count())
            .unwrap_or(u16::MAX)
            .clamp(3, COMMAND_MAX_BODY_ROWS),
        band_rows: u16::from(is_narrow(area)),
        hints: vec![
            ("↑↓", "choose"),
            ("↵", "run"),
            ("Ctrl+L", "clear"),
            ("Esc", "close"),
        ],
    }
}

/// Rows the command list shows in `area`, for paging.
pub(super) fn page_rows(commands: &CommandPalette, area: Rect) -> usize {
    family_layout(&command_frame(commands, area), area)
        .map_or(0, |layout| usize::from(layout.body.height))
}

/// Ctrl+K: command names with their registry descriptions, sized from the unfiltered list.
pub(super) fn render_command_palette(
    commands: &CommandPalette,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    let filtered = commands.filtered_commands();
    let narrow = is_narrow(area);
    let Some(layout) = render_family_frame(&command_frame(commands, area), area, buf) else {
        return;
    };
    render_editor(
        &commands.filter,
        layout.search,
        true,
        cursor_visible,
        Some("Search commands"),
        buf,
    );
    if filtered.is_empty() {
        render_message(
            "No commands match. Ctrl+L clears search.",
            subtle_color(),
            layout.body,
            buf,
        );
        return;
    }
    let row_width = layout.body.width.saturating_sub(2);
    let name_width = inline_name_width(&filtered).min(usize::from(row_width / 2));
    let lines = filtered
        .iter()
        .map(|command| {
            let mut spans = vec![Span::styled(
                padded_name(&command.display_name(), name_width),
                Style::default().fg(text_color()).bg(modal_bg()),
            )];
            if !narrow {
                spans.push(Span::styled(
                    command.description.clone(),
                    Style::default().fg(subtle_color()).bg(modal_bg()),
                ));
            }
            row_line(spans, Vec::new(), row_width)
        })
        .collect();
    let selected = selected_command_index(filtered.len(), commands.selected);
    let start = commands.list_start(&filtered, usize::from(layout.body.height));
    render_rows(lines, selected, start, RowFocus::Focused, layout.body, buf);
    if narrow && let Some(command) = selected.and_then(|index| filtered.get(index)) {
        render_message(&command.description, subtle_color(), layout.band, buf);
    }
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
        selectable_row_width(list_area.width, COMMAND_HIGHLIGHT_SYMBOL),
        app_bg(),
    );
    render_selectable_list(
        command_lines,
        selected_command_index(filtered_commands.len(), commands.selected),
        COMMAND_HIGHLIGHT_SYMBOL,
        list_area,
        Style::default().fg(text_color()).bg(app_bg()),
        buf,
    );
}

fn command_menu_rows(command_count: usize, available_rows: u16) -> u16 {
    let row_count = if command_count == 0 {
        1
    } else {
        u16::try_from(command_count).unwrap_or(u16::MAX)
    };
    row_count.min(COMMAND_MENU_MAX_ROWS).min(available_rows)
}

fn command_lines(commands: &[CommandItem], row_width: u16, bg: Color) -> Vec<Line<'static>> {
    if commands.is_empty() {
        return vec![empty_command_line("No commands found", row_width, bg)];
    }

    let name_width = inline_name_width(commands);

    commands
        .iter()
        .map(|command| {
            Line::from(Span::styled(
                command_row_text(command, row_width, name_width),
                Style::default().fg(text_color()).bg(bg),
            ))
        })
        .collect()
}

fn command_row_text(command: &CommandItem, row_width: u16, name_width: usize) -> String {
    pad_to_width(
        format!(
            "{}{}",
            padded_name(&command.display_name(), name_width),
            command.description,
        ),
        row_width,
    )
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

fn empty_command_line(message: &str, row_width: u16, bg: Color) -> Line<'static> {
    Line::from(Span::styled(
        pad_to_width(message.to_string(), row_width),
        Style::default().fg(subtle_color()).bg(bg),
    ))
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, buffer::CellWidth, layout::Rect, style::Modifier};

    use super::super::super::theme::accent_color;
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

    fn rendered(commands: &CommandPalette, width: u16, height: u16) -> (Buffer, Rect) {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_command_palette(commands, area, true, &mut buffer);
        (buffer, area)
    }

    fn row_containing(buffer: &Buffer, area: Rect, needle: &str) -> Option<(u16, String)> {
        (area.top()..area.bottom())
            .map(|y| (y, buffer_row(buffer, area, y)))
            .find(|(_, row)| row.contains(needle))
    }

    #[test]
    fn dialog_rows_show_command_names_beside_descriptions() {
        let (buffer, area) = rendered(&dialog_commands(), 100, 30);

        let (y, row) = row_containing(&buffer, area, "/sessions").expect("sessions row");
        assert!(row.contains("Switch session"), "{row}");
        let (_, title) = row_containing(&buffer, area, "Commands").expect("title row");
        assert!(
            title
                .trim_end()
                .trim_end_matches('│')
                .trim_end()
                .ends_with("commands"),
            "{title}"
        );
        assert!(!title.contains('╱'), "no diagonal ornament: {title}");
        let (selected_y, selected) = row_containing(&buffer, area, "/model").expect("model row");
        assert!(selected.contains("→ /model"), "{selected}");
        let x = u16::try_from(selected.find("/model").unwrap()).unwrap();
        let cell = &buffer[(x, selected_y)];
        assert_eq!((cell.fg, cell.bg), (app_bg(), accent_color()));
        assert!(!cell.modifier.contains(Modifier::DIM));
        assert!(y > selected_y);
        assert!(row_containing(&buffer, area, "Ctrl+L clear").is_some());
    }

    #[test]
    fn narrow_dialog_keeps_names_and_moves_the_description_to_the_band() {
        let (buffer, area) = rendered(&dialog_commands(), 40, 12);

        let (_, model) = row_containing(&buffer, area, "/model").expect("model row");
        assert!(!model.contains("Select model"), "{model}");
        assert!(row_containing(&buffer, area, "Select model").is_some());
        assert!(row_containing(&buffer, area, "Esc close").is_some());
    }

    #[test]
    fn empty_and_too_small_states_are_explained() {
        let mut commands = dialog_commands();
        commands.filter.insert_str("zzzz");
        let (buffer, area) = rendered(&commands, 80, 24);
        assert!(
            row_containing(&buffer, area, "No commands match. Ctrl+L clears search.").is_some()
        );

        let (buffer, area) = rendered(&dialog_commands(), 30, 7);
        assert!(row_containing(&buffer, area, "Terminal too small").is_some());
    }

    #[test]
    fn inline_command_rows_show_command_and_description() {
        let command = command("sessions");
        let row = command_row_text(&command, 40, 14);
        let description_start = row
            .find("Switch session")
            .expect("description should be present");

        assert!(row.starts_with("/sessions"));
        assert_eq!(row.as_str().cell_width(), 40);
        assert_eq!(row[..description_start].cell_width(), 14);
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
            // The selected first row is filled with the accent across the full menu width.
            let (bg, fg) = if row == menu.y {
                (accent_color(), app_bg())
            } else {
                (app_bg(), text_color())
            };
            for column in menu.left()..menu.right() {
                let cell = &buffer[(column, row)];
                assert_eq!((cell.bg, cell.fg), (bg, fg), "cell ({column}, {row})");
                assert!(
                    !cell
                        .modifier
                        .intersects(Modifier::DIM | Modifier::CROSSED_OUT)
                );
            }
        }
        assert_ne!(buffer[(menu.x, menu.y)].symbol(), "─");
    }
}
