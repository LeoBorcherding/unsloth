use ratatui::{
    style::Style,
    symbols::border,
    widgets::{Block, Borders},
};

use super::theme::{TEXT, input_border_style};

pub(super) fn inline_menu_block() -> Block<'static> {
    Block::default()
        .borders(Borders::LEFT)
        .border_set(border::Set {
            vertical_left: "▌",
            ..border::PLAIN
        })
        .border_style(input_border_style())
        .style(Style::default().fg(TEXT))
}
