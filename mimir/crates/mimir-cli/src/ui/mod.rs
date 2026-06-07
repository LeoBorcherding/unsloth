mod conversation;
mod highlight;
mod layout;
mod markdown;
mod overlays;
mod prompt;
mod theme;

use ratatui::{
    buffer::Buffer,
    layout::{Constraint, Layout, Rect},
    style::Style,
    widgets::{Paragraph, Widget, Wrap},
};

use crate::app::App;

use self::conversation::conversation_lines;
use self::layout::{PROMPT_HEIGHT, effective_scroll_offset};
use self::overlays::render_overlay;
use self::prompt::render_prompt_area;
use self::theme::{APP_BG, MUTED_TEXT, SURFACE_BG, TEXT};

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        buf.set_style(area, Style::default().fg(TEXT).bg(APP_BG));

        let chunks = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(PROMPT_HEIGHT),
        ])
        .split(area);
        let messages_area = chunks[0];
        let status_area = chunks[1];
        let input_area = chunks[2];

        let messages = conversation_lines(self, messages_area.width);
        let scroll_offset = effective_scroll_offset(
            messages.len(),
            messages_area.height,
            self.state.sticky_bottom,
            self.state.scroll_from_bottom,
            self.state.scroll_offset,
        );
        Paragraph::new(messages)
            .style(Style::default().fg(TEXT).bg(SURFACE_BG))
            .wrap(Wrap { trim: false })
            .scroll((scroll_offset, 0))
            .render(messages_area, buf);

        let status = format!(
            "{} · turns {} · tools {} · in {} / out {} · ${:.4}",
            self.state.status,
            self.state.turn_count,
            self.state.tool_count,
            self.state.input_tokens,
            self.state.output_tokens,
            self.state.cost_usd,
        );
        Paragraph::new(status)
            .style(Style::default().fg(MUTED_TEXT).bg(APP_BG))
            .render(status_area, buf);

        render_prompt_area(self, input_area, buf);
        render_overlay(&self.state.overlay, area, self.state.cursor_visible, buf);
    }
}
