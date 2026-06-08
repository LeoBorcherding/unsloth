use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    symbols::border,
    text::Span,
    widgets::{Block, Borders, Paragraph, Widget},
};

use crate::app::App;
use crate::state::{Overlay, PromptEditor};

use super::{
    layout::prompt_layout,
    theme::{PROMPT_BG, SUBTLE_TEXT, TEXT, cursor_style, prompt_marker_style, prompt_style},
};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";

pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    let line_count = match &app.state.overlay {
        Overlay::CommandMenu(commands) => commands.filter.line_count(),
        _ => app.state.prompt.line_count(),
    };
    let (_, editor_area) = prompt_layout(area, line_count);
    render_prompt_border(area, buf);

    if app.state.is_streaming {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style)).render(editor_area, buf);
        return;
    }

    if let Overlay::CommandMenu(commands) = &app.state.overlay {
        render_prompt_editor(&commands.filter, editor_area, app.state.cursor_visible, buf);
        return;
    }

    let cursor_visible = app.state.cursor_visible && !app.state.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(editor_area, cursor_visible, buf);
        return;
    }

    render_prompt_editor(&app.state.prompt, editor_area, cursor_visible, buf);
}

fn render_prompt_border(area: Rect, buf: &mut Buffer) {
    Block::default()
        .borders(Borders::LEFT)
        .border_set(border::Set {
            vertical_left: "▌",
            ..border::PLAIN
        })
        .border_style(prompt_marker_style())
        .style(prompt_style())
        .render(area, buf);
}

fn render_prompt_editor(editor: &PromptEditor, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let mut prompt = editor.textarea().clone();
    prompt.set_style(prompt_style().fg(TEXT));
    if !cursor_visible {
        prompt.set_cursor_style(Style::default().fg(PROMPT_BG).bg(PROMPT_BG));
    }
    (&prompt).render(area, buf);
}

fn render_empty_prompt(area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    if cursor_visible {
        Paragraph::new(Span::styled(" ", cursor_style()))
            .render(Rect::new(area.x, area.y, 1, 1), buf);
    }
    Paragraph::new(Span::styled(
        PROMPT_PLACEHOLDER,
        prompt_style().fg(SUBTLE_TEXT),
    ))
    .render(
        Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(1),
            1,
        ),
        buf,
    );
}

#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect};

    use crate::{app::App, commands::CommandPalette, state::Overlay};

    use super::*;

    #[tokio::test]
    async fn inline_command_menu_filter_renders_in_prompt_area() {
        let mut app = App::new();
        app.state.insert_str("draft");
        app.state.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("/"));
        assert!(!text.contains("draft"));
    }
}
