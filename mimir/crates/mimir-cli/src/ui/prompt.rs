use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::state::{Overlay, PromptEditor, TranscriptExpansion};

use super::{
    layout::{PROMPT_GUTTER_WIDTH, prompt_layout},
    theme::{SUBTLE_TEXT, TEXT, cursor_style, prompt_marker_style, prompt_style},
};

const PROMPT_PLACEHOLDER: &str = "Type a prompt and press Enter";

pub(super) fn render_prompt_area(app: &App, area: Rect, buf: &mut Buffer) {
    let prompt_style = prompt_style();
    buf.set_style(area, prompt_style);

    if app.state.transcript.transcript_expansion_is_open() {
        render_transcript_controls(app.state.transcript.transcript_expansion(), area, buf);
        return;
    }

    let line_count = match &app.state.view.overlay {
        Overlay::CommandMenu(commands) => commands.filter.line_count(),
        _ => app.state.prompt.line_count(),
    };
    let (marker_y, editor_area) = prompt_layout(area, line_count);
    render_prompt_marker(area, marker_y, buf);

    if app.state.view.is_streaming {
        Paragraph::new(Span::styled("Ctrl-C to cancel", prompt_style)).render(editor_area, buf);
        return;
    }

    if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
        render_prompt_editor(
            &commands.filter,
            editor_area,
            app.state.view.cursor_visible,
            buf,
        );
        return;
    }

    let cursor_visible = app.state.view.cursor_visible && !app.state.view.overlay.is_open();
    if app.state.prompt.is_empty() {
        render_empty_prompt(editor_area, cursor_visible, buf);
        return;
    }

    render_prompt_editor(&app.state.prompt, editor_area, cursor_visible, buf);
}

fn render_prompt_marker(area: Rect, marker_y: u16, buf: &mut Buffer) {
    Paragraph::new(Span::styled("> ", prompt_marker_style())).render(
        Rect::new(area.x, marker_y, area.width.min(PROMPT_GUTTER_WIDTH), 1),
        buf,
    );
}

fn render_prompt_editor(editor: &PromptEditor, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let mut prompt = editor.textarea().clone();
    prompt.set_style(prompt_style().fg(TEXT));
    if !cursor_visible {
        prompt.set_cursor_style(Style::default());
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

fn render_transcript_controls(mode: TranscriptExpansion, area: Rect, buf: &mut Buffer) {
    let rule = "─".repeat(usize::from(area.width));
    Paragraph::new(Line::from(Span::styled(
        rule,
        prompt_style().fg(SUBTLE_TEXT),
    )))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);

    render_centered_control("esc to exit", area, 1, buf);
    let show_more = match mode {
        TranscriptExpansion::LatestAssistant => "ctrl + n to show more",
        TranscriptExpansion::FullSession | TranscriptExpansion::None => "full transcript",
    };
    render_centered_control(show_more, area, 2, buf);
}

fn render_centered_control(text: &str, area: Rect, row: u16, buf: &mut Buffer) {
    if row >= area.height {
        return;
    }
    let text_width = u16::try_from(text.len()).unwrap_or(u16::MAX);
    let x = area
        .x
        .saturating_add(area.width.saturating_sub(text_width) / 2);
    Paragraph::new(Span::styled(
        text.to_string(),
        prompt_style().fg(SUBTLE_TEXT),
    ))
    .render(
        Rect::new(
            x,
            area.y.saturating_add(row),
            area.width.saturating_sub(x - area.x),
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
        app.state.view.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));
        let area = Rect::new(0, 0, 40, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains('/'));
        assert!(!text.contains("draft"));
    }

    #[tokio::test]
    async fn transcript_controls_replace_prompt_area() {
        let mut app = App::new();
        app.state.insert_str("draft");
        app.state.open_latest_assistant_transcript();
        let area = Rect::new(0, 0, 80, 3);
        let mut buffer = Buffer::empty(area);

        render_prompt_area(&app, area, &mut buffer);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("esc to exit"));
        assert!(text.contains("ctrl + n to show more"));
        assert!(!text.contains("draft"));
    }
}
