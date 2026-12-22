use ratatui::{buffer::Buffer, layout::Rect};

use crate::app::App;

use super::*;

fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
    (area.x..area.right())
        .map(|column| buffer[(column, row)].symbol())
        .collect::<String>()
}

#[tokio::test]
async fn prompt_render_cache_does_not_reuse_projection_across_sessions() {
    let mut first = App::new();
    let mut second = App::new();
    first.state.prompt.replace_text("old draft");
    second.state.prompt.replace_text("new draft");
    let width = prompt_area_width(80, false);
    let area = Rect::new(0, 0, width, PROMPT_HEIGHT);
    let mut cache = PromptRenderCache::default();

    let mut first_buffer = Buffer::empty(area);
    render_prompt_area_cached(&first, area, &mut cache, &mut first_buffer);
    let mut second_buffer = Buffer::empty(area);
    render_prompt_area_cached(&second, area, &mut cache, &mut second_buffer);
    let rendered = row_text(&second_buffer, area, 1);

    assert!(rendered.contains("new draft"));
    assert!(!rendered.contains("old draft"));
}

#[tokio::test]
async fn transcript_controls_replace_prompt_area() {
    let mut app = App::new();
    app.state.insert_str("draft");
    app.state.open_latest_assistant_transcript();
    let area = Rect::new(0, 0, 80, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let text = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect::<String>();
    assert!(text.contains("Esc to exit"));
    assert!(text.contains("Ctrl+N to show more"));
    assert!(!text.contains("draft"));
    assert!(
        buffer
            .content
            .iter()
            .all(|cell| cell.bg == super::super::theme::app_bg())
    );
}
