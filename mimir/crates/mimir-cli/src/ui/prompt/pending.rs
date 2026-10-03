use ratatui::{
    buffer::Buffer,
    layout::Rect,
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::{
    state::PendingInput,
    ui::{subagents::single_line, text::width::truncate_to_width_with_ellipsis, theme},
};

pub(in crate::ui) fn render_pending_inputs(inputs: &[PendingInput], area: Rect, buf: &mut Buffer) {
    let Some(latest) = inputs.last() else {
        return;
    };
    let label = match inputs.len() {
        1 => "↳ queued · ".to_string(),
        count => format!("↳ {count} queued · "),
    };
    let text_width = usize::from(area.width).saturating_sub(Span::raw(&label).width());
    let text = truncate_to_width_with_ellipsis(&single_line(latest.text()), text_width);
    Paragraph::new(Line::from(vec![
        Span::styled(label, theme::muted_style()),
        Span::styled(text, theme::body_style()),
    ]))
    .render(area, buf);
}
